"""
PRTLS Analysis tab.

Foundational slice (see conversation): the tab layout (two stacked plot
windows on the left - 'Mean Lifetime/O2 Plot' and 'O2 Activity Plot' - matching the
Calibration tab's left-column-takes-most-of-the-width pattern), an Import
button that loads every measurement subfolder's o2_vs_time_data.csv from a
previously-saved PRTLS run, a 'Measurement Data' dropdown listing what got
loaded, and a Plot button that displays the selected measurement's O2 data
(mean +/- std per ROI) in the Timelapse Mean Lifetime Plot window.

Deliberately NOT included yet (future rounds, per the agreed ordering):
Finite Difference / Slope / Integral tools with draggable windows, "Add to
O2 Activity Data", and the second Measurements-list/aggregate-plotting
system for the O2 Activity Plot window.
"""

import os
import csv

import numpy as np

from PySide6.QtWidgets import (
    QWidget, QLabel, QPushButton, QComboBox, QVBoxLayout, QHBoxLayout,
    QGroupBox, QFileDialog, QMessageBox, QSizePolicy, QCheckBox,
    QDoubleSpinBox, QDialog, QLineEdit, QStylePainter, QStyleOptionComboBox,
    QStyle, QListWidget, QListWidgetItem, QAbstractItemView,
    QStyledItemDelegate, QInputDialog, QFormLayout
)
from PySide6.QtCore import Qt, QPoint
from matplotlib.ticker import MaxNLocator
from PySide6.QtGui import QPalette, QColor

from roi_canvas import TimeSeriesCanvas, TimeSeriesToolbar, UNIT_ABBREV


class CenteredPlaceholderComboBox(QComboBox):
    """A QComboBox whose placeholder text (shown only while it has no
    items) is drawn horizontally centered, rather than Qt's default
    left-aligned placeholder position. Falls back to entirely normal
    QComboBox painting - including normal, left-aligned item text - the
    moment it has any items."""

    def paintEvent(self, event):
        if self.count() > 0 or not self.placeholderText():
            super().paintEvent(event)
            return
        painter = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        opt.currentText = ""  # draw the frame/dropdown-arrow only here - the placeholder text itself is drawn centered, below
        painter.drawComplexControl(QStyle.CC_ComboBox, opt)
        text_rect = self.style().subControlRect(QStyle.CC_ComboBox, opt, QStyle.SC_ComboBoxEditField, self)
        painter.setPen(self.palette().color(QPalette.Disabled, QPalette.Text))
        painter.drawText(text_rect, Qt.AlignCenter, self.placeholderText())


class _DisabledDarkDelegate(QStyledItemDelegate):
    """Paints disabled combo-box dropdown items (ones already plotted,
    therefore not currently selectable) with a persistently dark
    background, rather than relying solely on the style's own disabled-
    text color - which can be subtle enough to be easy to miss,
    especially next to items that light up with a highlight color while
    genuinely hovered. This gives a constant, always-visible cue that
    doesn't depend on noticing a text-color difference, and doesn't
    change on hover the way the enabled items do."""

    _DARK_BG = QColor(45, 45, 45)
    _DARK_TEXT = QColor(140, 140, 140)

    def paint(self, painter, option, index):
        if not (index.flags() & Qt.ItemIsEnabled):
            painter.save()
            painter.fillRect(option.rect, self._DARK_BG)
            text = index.data(Qt.DisplayRole)
            painter.setPen(self._DARK_TEXT)
            painter.drawText(option.rect.adjusted(4, 0, -4, 0), Qt.AlignVCenter | Qt.AlignLeft, str(text))
            painter.restore()
        else:
            super().paint(painter, option, index)



class PRTLAnalysisController:
    """Builds the PRTLS Analysis tab. `main_window` is the MainWindow
    instance - used here only for parenting dialogs (this tab is otherwise
    self-contained, working purely from files on disk)."""

    # cycled through as more analysis windows are added, so each one is
    # visually distinguishable - same transparent axvspan/axvline look as
    # before, just a different color per window
    _WINDOW_COLORS = ["#4aa3ff", "#ff8c42", "#4caf50", "#e91e63", "#9c27b0", "#ffc107", "#00bcd4", "#ff5252"]

    def __init__(self, main_window):
        self.main = main_window
        self.main_folder = None
        self.po2_unit = "% Air Sat"  # actual pO2 unit for whatever's currently imported - set by _load_folder from calibration_info.json (falls back to this app's own default)
        # {subfolder_name: {"t_unit": str, "rois": {roi_id: {"t": [...], "mean": [...], "std": [...]}}}}
        self.loaded_data = {}

        # --- Finite Difference / Slope / Integral / Mean analysis window state ---
        self.active_tool = None  # "finite_difference" | "slope" | "integral" | "mean" | None
        self._windows = []  # list of {"x": [x0, x1], "color": "#rrggbb", "artists": [...]} - one entry per draggable analysis window currently on the Timelapse Mean Lifetime Plot
        self._selected_window_idx = None  # which entry in self._windows the t1/t2 spinboxes currently edit - set on add, or on grabbing a window's edge
        self._dragging = None  # (window_idx, edge_idx) while a window edge is being dragged, else None
        self.postprocessed_cache = []  # list of {name, tool, measurement, window_x, t_unit, results}
        self._postprocessed_plot_order = None  # list of names currently plotted in the O2 Activity Plot, in that order - None if nothing's plotted yet. Drives the Plot/Edit O2 Activity Data Plot button's label and, when editing, what the dialog is pre-populated with.
        self._plotted_measurements = []  # list of measurement names currently on the Mean Lifetime/O2 Plot, in the order added via Plot Exclusively/Add to Plot - drives which dropdown entries are disabled and what Clear/Clear All operate on
        self._x_mode = "time"  # what the Mean Lifetime/O2 Plot's x-axis shows: "time" or "measurement" (the measurement number) - purely a DISPLAY choice, see _set_x_mode; every calculation (rates, integrals) stays in real time either way
        self._last_std_method = "pixel spread"  # how the std of the most recent tool calculation was obtained - see _compute_tool_results
        self._popout_dialogs = []  # open "Expand" windows for either plot - kept alive here so they aren't garbage collected, and torn down on close (see _popout_plot)

        self.widget = self._build_tab()

    def _build_tab(self):
        tab = QWidget()
        outer = QHBoxLayout(tab)

        # ================= LEFT SIDE: two stacked plot windows ===========
        left = QVBoxLayout()
        left.setSpacing(6)

        prtls_plot_gb = QGroupBox("Mean Lifetime/O2 Plot")
        self._prtls_plot_gb = prtls_plot_gb
        prtls_plot_v = QVBoxLayout(prtls_plot_gb)
        self._prtls_plot_v = prtls_plot_v
        self.prtls_plot_canvas = TimeSeriesCanvas("O2 data", "pO2", show_title=False)
        self.prtls_plot_canvas.show_legend = False  # a small "ROI N" box floating over the plot, per explicit request to remove it
        self.prtls_plot_canvas.show_std = False  # error bars (std) are opt-in here, via the plot's own Settings window - unlike Timelapse Imaging's plots, which default to showing them
        self.prtls_plot_canvas.setMinimumHeight(200)
        self.prtls_plot_canvas.mpl_connect("button_press_event", self._on_canvas_press)
        self.prtls_plot_canvas.mpl_connect("motion_notify_event", self._on_canvas_motion)
        self.prtls_plot_canvas.mpl_connect("button_release_event", self._on_canvas_release)
        toolbar_row = QHBoxLayout()
        toolbar_row.addStretch(1)
        prtls_expand_btn = QPushButton("Expand")
        prtls_expand_btn.setToolTip("Open this plot in its own window")
        prtls_expand_btn.clicked.connect(lambda: self._popout_plot(self.prtls_plot_canvas, "Mean Lifetime/O2 Plot"))
        toolbar_row.addWidget(prtls_expand_btn)
        self.prtls_plot_toolbar = TimeSeriesToolbar(self.prtls_plot_canvas, tab)
        # Home's own redraw can drop the analysis-window overlays (see
        # TimeSeriesToolbar.home's own comment) - re-add them right after
        self.prtls_plot_toolbar.on_home = self._redraw_all_windows
        toolbar_row.addWidget(self.prtls_plot_toolbar)
        prtls_settings_btn = QPushButton("Settings")
        prtls_settings_btn.setToolTip("Set this plot's axis limits, show/hide error bars, and switch the x-axis between time and measurement number")
        prtls_settings_btn.clicked.connect(lambda: self._open_plot_settings(self.prtls_plot_canvas, allow_xlabel_edit=False, allow_x_mode=True))
        toolbar_row.addWidget(prtls_settings_btn)
        toolbar_row.addStretch(1)
        prtls_plot_v.addLayout(toolbar_row)
        prtls_plot_v.addWidget(self.prtls_plot_canvas, stretch=1)
        left.addWidget(prtls_plot_gb, stretch=1)

        post_plot_gb = QGroupBox("O2 Activity Plot")
        self._post_plot_gb = post_plot_gb
        post_plot_v = QVBoxLayout(post_plot_gb)
        self._post_plot_v = post_plot_v
        self.post_plot_canvas = TimeSeriesCanvas("O2 Activity data", "Value (-)", show_title=False, xlabel_override="Value (-)")
        self.post_plot_canvas.show_legend = False  # same reasoning as prtls_plot_canvas above
        self.post_plot_canvas.show_std = False  # opt-in via Settings, same as prtls_plot_canvas above
        self.post_plot_canvas.setMinimumHeight(200)
        post_toolbar_row = QHBoxLayout()
        post_toolbar_row.addStretch(1)
        post_expand_btn = QPushButton("Expand")
        post_expand_btn.setToolTip("Open this plot in its own window")
        post_expand_btn.clicked.connect(lambda: self._popout_plot(self.post_plot_canvas, "O2 Activity Plot"))
        post_toolbar_row.addWidget(post_expand_btn)
        self.post_plot_toolbar = TimeSeriesToolbar(self.post_plot_canvas, tab)
        post_toolbar_row.addWidget(self.post_plot_toolbar)
        post_settings_btn = QPushButton("Settings")
        post_settings_btn.setToolTip("Set this plot's axis limits and x-axis label, and show/hide error bars")
        post_settings_btn.clicked.connect(lambda: self._open_plot_settings(self.post_plot_canvas, allow_xlabel_edit=True))
        post_toolbar_row.addWidget(post_settings_btn)
        post_toolbar_row.addStretch(1)
        post_plot_v.addLayout(post_toolbar_row)
        post_plot_v.addWidget(self.post_plot_canvas, stretch=1)
        left.addWidget(post_plot_gb, stretch=1)  # same stretch as Timelapse Mean Lifetime Plot above -> equal size

        outer.addLayout(left, stretch=1)

        # ================= RIGHT SIDE: controls ===========================
        panel = QWidget()
        panel.setMaximumWidth(360)
        panel.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        col = QVBoxLayout(panel)

        # --- controls for the Mean Lifetime/O2 Plot window (top) -----------
        data_gb = QGroupBox("Mean Lifetime/O2 Data")
        data_col = QVBoxLayout(data_gb)

        self.import_btn = QPushButton("Import")
        self.import_btn.setToolTip(
            "Select the main folder of a saved PRTLS run. Its combined data (the whole "
            "run) is loaded as 'All Measurements', and each measurement subfolder's own "
            "data (one light or dark cycle) under that subfolder's name."
        )
        self.import_btn.clicked.connect(self._on_import_clicked)
        data_col.addWidget(self.import_btn)

        self.measurement_data_cb = CenteredPlaceholderComboBox()
        self.measurement_data_cb.setPlaceholderText("Measurement Data")
        self.measurement_data_cb.setToolTip("Every measurement subfolder loaded from the imported PRTLS run.")
        self.measurement_data_cb.setItemDelegate(_DisabledDarkDelegate(self.measurement_data_cb))
        data_col.addWidget(self.measurement_data_cb)

        data_clear_row = QHBoxLayout()
        self.clear_data_btn = QPushButton("Clear Data")
        self.clear_data_btn.setToolTip("Removes the selected measurement's data - and its lines from the plot, if it is plotted.")
        self.clear_data_btn.clicked.connect(self._on_clear_data_clicked)
        data_clear_row.addWidget(self.clear_data_btn, stretch=1)
        self.clear_all_data_btn = QPushButton("Clear All Data")
        self.clear_all_data_btn.setToolTip("Removes every imported measurement's data, and empties the plot.")
        self.clear_all_data_btn.clicked.connect(self._on_clear_all_data_clicked)
        data_clear_row.addWidget(self.clear_all_data_btn, stretch=1)
        data_col.addLayout(data_clear_row)

        plot_row = QHBoxLayout()
        self.plot_exclusively_btn = QPushButton("Plot Exclusively")
        self.plot_exclusively_btn.setToolTip(
            "Plots the selected measurement's O2 data (mean \u00b1 std per ROI), "
            "replacing whatever is currently on the plot."
        )
        self.plot_exclusively_btn.clicked.connect(self._on_plot_exclusively_clicked)
        plot_row.addWidget(self.plot_exclusively_btn, stretch=1)
        self.add_to_plot_btn = QPushButton("Add to Plot")
        self.add_to_plot_btn.setToolTip(
            "Plots the selected measurement's O2 data (mean \u00b1 std per ROI) "
            "alongside whatever is already on the plot, rather than replacing it."
        )
        self.add_to_plot_btn.clicked.connect(self._on_add_to_plot_clicked)
        plot_row.addWidget(self.add_to_plot_btn, stretch=1)
        data_col.addLayout(plot_row)

        clear_row = QHBoxLayout()
        self.clear_plot_btn = QPushButton("Clear Plot")
        self.clear_plot_btn.setToolTip("Removes the most recently plotted measurement from the plot.")
        self.clear_plot_btn.clicked.connect(self._on_clear_clicked)
        clear_row.addWidget(self.clear_plot_btn, stretch=1)
        self.clear_all_plot_btn = QPushButton("Clear All Plots")
        self.clear_all_plot_btn.setToolTip("Removes every measurement currently on the plot.")
        self.clear_all_plot_btn.clicked.connect(self._on_clear_all_clicked)
        clear_row.addWidget(self.clear_all_plot_btn, stretch=1)
        data_col.addLayout(clear_row)

        window_btn_row = QHBoxLayout()
        self.add_window_btn = QPushButton("Add Window")
        self.add_window_btn.setToolTip(
            "Adds another draggable analysis window to the plot, in a new color, "
            "the same width as the most recently added window and placed just "
            "after it - or overlapping it if there's no room left in the current view."
        )
        self.add_window_btn.clicked.connect(self._on_add_window_clicked)
        window_btn_row.addWidget(self.add_window_btn, stretch=1)
        self.delete_window_btn = QPushButton("Delete Window")
        self.delete_window_btn.setToolTip("Removes the most recently added analysis window.")
        self.delete_window_btn.clicked.connect(self._on_delete_window_clicked)
        window_btn_row.addWidget(self.delete_window_btn, stretch=1)
        data_col.addLayout(window_btn_row)

        # --- "Calculate": Finite Difference/Slope/Integral/Mean tool
        # selection, the draggable window's edges, and Add to O2 Activity
        # Data - nested in its own titled box within Mean Lifetime/O2 Data ---
        calculate_gb = QGroupBox("Calculate")
        calculate_col = QVBoxLayout(calculate_gb)

        # Not an exclusive QButtonGroup: that would prevent unchecking the
        # currently-active tool by clicking it again (exactly the behavior
        # being added here) - mutual exclusivity between the four is instead
        # handled by hand in _on_tool_toggled, which still allows switching
        # from one straight to another the same way an exclusive group would.
        self.mean_ckb = QCheckBox("Mean O2 Concentration")
        self.mean_ckb.setToolTip("The average value across the selected window.")
        self.finite_diff_ckb = QCheckBox("Finite Difference O2 Activity Rate")
        self.finite_diff_ckb.setToolTip("The rate of change at every data point in the selected window (finite differences: central between neighbouring points, one-sided at the two edges) - one value per point, per ROI.")
        self.slope_ckb = QCheckBox("O2 Activity Rate")
        self.slope_ckb.setToolTip("The slope (rate of change over time) across the selected window.")
        self.integral_ckb = QCheckBox("Cumulative O2 Exposure")
        self.integral_ckb.setToolTip("The area under the curve within the selected window.")
        self._tool_checkboxes = [
            (self.mean_ckb, "mean"),
            (self.finite_diff_ckb, "finite_difference"),
            (self.slope_ckb, "slope"),
            (self.integral_ckb, "integral"),
        ]
        for ckb, name in self._tool_checkboxes:
            ckb.toggled.connect(lambda checked, n=name: self._on_tool_toggled(n, checked))
            calculate_col.addWidget(ckb)

        # --- draggable window's edges, also editable directly here ---------
        window_row = QHBoxLayout()
        self.window_left_lbl = QLabel("t\u2081:")
        window_row.addWidget(self.window_left_lbl)
        self.window_left_x_sb = QDoubleSpinBox()
        self.window_left_x_sb.setDecimals(3)
        self.window_left_x_sb.setRange(-1e12, 1e12)
        self.window_left_x_sb.editingFinished.connect(lambda: self._on_window_x_edited(0))
        window_row.addWidget(self.window_left_x_sb)
        self.window_right_lbl = QLabel("t\u2082:")
        window_row.addWidget(self.window_right_lbl)
        self.window_right_x_sb = QDoubleSpinBox()
        self.window_right_x_sb.setDecimals(3)
        self.window_right_x_sb.setRange(-1e12, 1e12)
        self.window_right_x_sb.editingFinished.connect(lambda: self._on_window_x_edited(1))
        window_row.addWidget(self.window_right_x_sb)
        calculate_col.addLayout(window_row)

        self.add_to_postprocessed_btn = QPushButton("Add to O2 Activity Data")
        self.add_to_postprocessed_btn.setToolTip(
            "Caches the current window's Finite Difference/Slope/Integral/Mean "
            "result - use 'Save O2 Activity Data' below to write it to disk."
        )
        self.add_to_postprocessed_btn.clicked.connect(self._on_add_to_postprocessed_clicked)
        calculate_col.addWidget(self.add_to_postprocessed_btn)

        data_col.addWidget(calculate_gb)

        col.addWidget(data_gb)
        col.addStretch(1)

        # --- controls for the O2 Activity Plot window (bottom) ------------
        activity_gb = QGroupBox("O2 Activity Data")
        activity_col = QVBoxLayout(activity_gb)

        self.plot_postprocessed_btn = QPushButton("Plot O2 Activity Data")
        self.plot_postprocessed_btn.setToolTip(
            "Choose one or more saved O2 Activity Data entries, in the "
            "order to plot them, and show them in the O2 Activity Plot window above."
        )
        self.plot_postprocessed_btn.clicked.connect(self._on_plot_postprocessed_clicked)
        activity_col.addWidget(self.plot_postprocessed_btn)

        self.save_plotted_postprocessed_ckb = QCheckBox("Save Plotted O2 Activity Data")
        self.save_plotted_postprocessed_ckb.setChecked(True)
        self.save_plotted_postprocessed_ckb.setToolTip(
            "Saves what's currently shown in the O2 Activity Plot above: one "
            "2-column (x, y) file per ROI line, headed with the plot's own axis "
            "labels, plus an image of the plot itself."
        )
        activity_col.addWidget(self.save_plotted_postprocessed_ckb)

        self.save_all_postprocessed_ckb = QCheckBox("Save All O2 Activity Data")
        self.save_all_postprocessed_ckb.setChecked(True)
        self.save_all_postprocessed_ckb.setToolTip(
            "Saves every entry ever added via 'Add to O2 Activity Data' this "
            "session - whether or not it's part of what's currently plotted above "
            "- one file per entry, its tool (mean/finite difference/etc) in the filename."
        )
        activity_col.addWidget(self.save_all_postprocessed_ckb)

        self.save_postprocessed_btn = QPushButton("Save O2 Activity Data")
        self.save_postprocessed_btn.setToolTip(
            "Writes whichever of the two options above are checked to a folder you choose."
        )
        self.save_postprocessed_btn.clicked.connect(self._on_save_postprocessed_clicked)
        activity_col.addWidget(self.save_postprocessed_btn)

        col.addWidget(activity_gb)
        col.addStretch(1)

        outer.addWidget(panel)

        return tab

    # ------------------------------------------------------------------
    # Import
    # ------------------------------------------------------------------
    def _on_import_clicked(self):
        folder = QFileDialog.getExistingDirectory(
            self.widget, "Select the main folder of a saved PRTLS run", os.getcwd()
        )
        if not folder:
            return
        self._load_folder(folder)

    ALL_MEASUREMENTS = "All Measurements"  # name the combined, whole-run data is listed under

    def _load_folder(self, folder):
        """Imports a saved run's data. Two kinds of file can be in it, and
        BOTH are loaded:
          - the combined files at the folder's root - lifetime_o2_vs_time.csv
            (every measurement and ROI, with std) and/or
            lifetime_o2_rate_plot_data.csv (the same, plus measurement
            numbers) - merged into ONE dataset listed as "All Measurements";
          - each measurement subfolder's own o2_vs_time_data.csv /
            lifetime_vs_time_data.csv (one dark or light cycle each),
            listed under the subfolder's name, exactly as always.
        This used to be either/or - finding a combined file meant the
        per-cycle ones weren't imported at all."""
        try:
            entries = os.listdir(folder)
        except OSError as e:
            self._show_message("Could not open folder", str(e))
            return

        loaded = {}
        problems = []

        long_data = plot_data = None
        root_long = os.path.join(folder, "lifetime_o2_vs_time.csv")
        root_plot = os.path.join(folder, "lifetime_o2_rate_plot_data.csv")
        if os.path.exists(root_long):
            try:
                long_data = self._parse_long_csv(root_long)
            except Exception as e:
                problems.append(f"lifetime_o2_vs_time.csv: {e}")
        if os.path.exists(root_plot):
            try:
                plot_data = self._parse_plot_data_csv(root_plot)
            except Exception as e:
                problems.append(f"lifetime_o2_rate_plot_data.csv: {e}")
        all_data = self._merge_all_measurements(long_data, plot_data)
        if all_data is not None:
            self._ensure_measurement_numbers(all_data)
            loaded[self.ALL_MEASUREMENTS] = all_data

        subfolders = sorted(d for d in entries if os.path.isdir(os.path.join(folder, d)))
        for sf in subfolders:
            o2_csv = os.path.join(folder, sf, "o2_vs_time_data.csv")
            lifetime_csv = os.path.join(folder, sf, "lifetime_vs_time_data.csv")
            if os.path.exists(o2_csv):
                try:
                    loaded[sf] = self._parse_csv(o2_csv, value_suffix="pO2")
                except Exception as e:
                    problems.append(f"{sf}: {e}")
            elif os.path.exists(lifetime_csv):
                # no O2 calibration was active for this run - fall back
                # to the lifetime data instead of skipping the
                # subfolder entirely, so non-O2-calibrated data can
                # still be imported and analyzed
                try:
                    loaded[sf] = self._parse_csv(lifetime_csv, value_suffix="lifetime")
                except Exception as e:
                    problems.append(f"{sf}: {e}")
            if sf in loaded:
                # a cycle's own file has no measurement numbers - take them
                # from the same moments in the combined data when there is
                # some, so a cycle's x-axis agrees with "All Measurements"
                self._ensure_measurement_numbers(loaded[sf], all_data)

        if all_data is not None:
            self._fill_missing_std(all_data, [d for k, d in loaded.items() if k != self.ALL_MEASUREMENTS])

        # per-block values of each ROI (written next to the combined files):
        # what the errors of slopes, integrals and means are worked out from
        blocks_path = os.path.join(folder, "lifetime_o2_blocks.csv")
        if loaded and os.path.exists(blocks_path):
            try:
                blocks = self._parse_blocks_csv(blocks_path)
                for dataset in loaded.values():
                    self._attach_blocks(dataset, blocks)
            except Exception as e:
                problems.append(f"lifetime_o2_blocks.csv: {e} (errors will be estimated from the pixel spread instead)")

        if not loaded:
            self._show_message(
                "No data found",
                "None of the files PRTLS writes were found in this folder: no "
                "lifetime_o2_vs_time.csv or lifetime_o2_rate_plot_data.csv at its root (from "
                "'Save lifetime/O2/rate plot data'), and no measurement subfolder with an "
                "o2_vs_time_data.csv/lifetime_vs_time_data.csv (from a live sequence).",
                icon=QMessageBox.Warning,
            )
            return
        if problems:
            self._show_message(
                "Some measurement data could not be read",
                "The following could not be read and were skipped:\n" + "\n".join(problems),
                icon=QMessageBox.Warning,
            )

        self._empty_plot()  # the plot shows the PREVIOUS import's data, which is being replaced - leaving it up would show data the dropdown no longer has
        self.main_folder = folder
        self.loaded_data = loaded
        self.po2_unit = self._read_po2_unit(folder)
        self.measurement_data_cb.clear()
        # the whole-run data first, then each cycle in order
        self.measurement_data_cb.addItems(
            ([self.ALL_MEASUREMENTS] if self.ALL_MEASUREMENTS in loaded else [])
            + sorted(k for k in loaded if k != self.ALL_MEASUREMENTS))
        if self.measurement_data_cb.count() > 0:
            self.measurement_data_cb.setCurrentIndex(0)  # show/select the first measurement immediately, rather than leaving the "Measurement Data" placeholder up until the dropdown is clicked

    @staticmethod
    def _normalize_t_unit(unit):
        """The per-cycle files name the time unit in full ('seconds') and the
        combined ones abbreviate it ('s') - normalised to the full word,
        which is what the rest of this tab (axis labels, rate units)
        expects, so data from either kind of file reads the same."""
        return {abbr: full for full, abbr in UNIT_ABBREV.items()}.get(unit, unit)

    def _merge_all_measurements(self, long_data, plot_data):
        """The one "All Measurements" dataset out of whichever combined
        files exist: lifetime_o2_vs_time.csv (long_data) has the standard
        deviations; lifetime_o2_rate_plot_data.csv (plot_data) has the
        measurement numbers. With both, long_data is the base and gets the
        numbers (matched row for row per ROI, only when the two agree on
        how many rows that ROI has); with just one, that one is used as it is."""
        if long_data is None:
            return plot_data
        if plot_data is None:
            return long_data
        for roi_id, series in long_data["rois"].items():
            other = plot_data["rois"].get(roi_id)
            if other is not None and len(other["t"]) == len(series["t"]):
                series["meas"] = list(other["meas"])
        return long_data

    def _ensure_measurement_numbers(self, data, reference=None):
        """Makes sure every ROI series of `data` has "meas": a measurement
        number for each of its points, in step with "t". Series that
        already carry real numbers keep them. Otherwise they come from the
        `reference` dataset (All Measurements) by matching each point's time
        - to within the rounding the files were written with - so numbers
        mean the same thing in every dataset; and failing that they are
        simply 1, 2, 3, ... in order."""
        for series in data["rois"].values():
            n = len(series["t"])
            meas = series.get("meas")
            if meas is not None and len(meas) == n and all(m is not None for m in meas):
                continue
            numbers = self._numbers_from_reference(series["t"], reference) if reference is not None else None
            series["meas"] = numbers if numbers is not None else [float(i) for i in range(1, n + 1)]

    @staticmethod
    def _fill_missing_std(target, sources):
        """Standard deviations for target's points that have none, taken
        from the same moments (same ROI, same quantity - lifetime or O2) in
        the other datasets. "All Measurements" read from
        lifetime_o2_rate_plot_data.csv alone has no std (that file doesn't
        carry any), while the per-cycle files do - so without this, error bars
        on the whole-run plot would silently show nothing for a run saved
        without lifetime_o2_vs_time.csv. Points with no match are left NaN
        (no error bar); existing values are never overwritten."""
        for roi_id, series in target["rois"].items():
            ref = []
            for src in sources:
                other = src["rois"].get(roi_id)
                if other is not None and src.get("value_kind") == target.get("value_kind"):
                    ref.extend(zip(other["t"], other["std"]))
            if not ref:
                continue
            ref.sort(key=lambda p: p[0])
            ref_t = np.array([p[0] for p in ref], dtype=float)
            ref_s = np.array([p[1] for p in ref], dtype=float)
            ts = np.asarray(series["t"], dtype=float)
            pos = np.searchsorted(ref_t, ts)
            left = np.clip(pos - 1, 0, len(ref_t) - 1)
            right = np.clip(pos, 0, len(ref_t) - 1)
            nearest = np.where(np.abs(ref_t[left] - ts) <= np.abs(ref_t[right] - ts), left, right)
            matched = np.abs(ref_t[nearest] - ts) <= np.maximum(1e-3, 1e-4 * np.abs(ts))
            filled = list(series["std"])
            for i in range(len(filled)):
                if (filled[i] is None or np.isnan(filled[i])) and matched[i]:
                    filled[i] = float(ref_s[nearest[i]])
            series["std"] = filled

    @staticmethod
    def _numbers_from_reference(times, reference):
        """Measurement numbers for `times`, looked up at the nearest time in
        the reference dataset's first ROI series; None unless EVERY time
        finds a match (a time that matches nothing means the two aren't
        from the same run, and half-matched numbers would be worse than
        none)."""
        ref = next(iter(reference["rois"].values()), None)
        if ref is None or not ref["t"] or len(ref.get("meas", [])) != len(ref["t"]):
            return None
        ref_t = np.asarray(ref["t"], dtype=float)
        ref_m = np.asarray(ref["meas"], dtype=float)
        order = np.argsort(ref_t)
        ref_t, ref_m = ref_t[order], ref_m[order]
        ts = np.asarray(times, dtype=float)
        pos = np.searchsorted(ref_t, ts)
        left = np.clip(pos - 1, 0, len(ref_t) - 1)
        right = np.clip(pos, 0, len(ref_t) - 1)
        nearest = np.where(np.abs(ref_t[left] - ts) <= np.abs(ref_t[right] - ts), left, right)
        tolerance = np.maximum(1e-3, 1e-4 * np.abs(ts))
        if np.any(np.abs(ref_t[nearest] - ts) > tolerance):
            return None
        return [float(m) for m in ref_m[nearest]]

    @staticmethod
    def _read_po2_unit(folder):
        """Reads the pO2 unit (e.g. '% Air Sat') that was actually active
        for this run, from calibration_info.json at the folder's root (see
        export_calibration_info in main.py) - falls back to '% Air Sat'
        (this app's own default unit) if that file, or that specific
        field, isn't present, rather than leaving the O2 y-axis unlabeled."""
        import json
        path = os.path.join(folder, "calibration_info.json")
        try:
            with open(path) as f:
                data = json.load(f)
            unit = data.get("calibration_data", {}).get("pO2_unit")
            if unit:
                return unit
        except (OSError, ValueError, KeyError):
            pass
        return "% Air Sat"

    def _show_message(self, title, text, icon=QMessageBox.Information):
        # deliberately an explicit instance (msg.exec()), not the static
        # QMessageBox.warning()/.information() convenience methods - those
        # don't route through the same exec() and are much harder to work
        # with/test reliably
        msg = QMessageBox(self.widget)
        msg.setIcon(icon)
        msg.setWindowTitle(title)
        msg.setText(text)
        msg.exec()

    def _parse_csv(self, path, value_suffix="pO2"):
        """Reads a per-stage wide-format data file written by prtl.py's
        _write_stage_plot_data - t_<unit>,ROI<id>_mean_<suffix>,
        ROI<id>_std_<suffix>, ROI<id2>_mean_<suffix>, ... - either
        o2_vs_time_data.csv (value_suffix="pO2") or, for a run with no O2
        calibration active, lifetime_vs_time_data.csv
        (value_suffix="lifetime") instead."""
        with open(path, newline="") as f:
            reader = csv.reader(f, delimiter="\t")
            header = next(reader)
            rows = list(reader)
        if not header or not header[0].startswith("t_"):
            raise ValueError("unrecognized header - not a PRTLS-written data file")
        t_unit = self._normalize_t_unit(header[0][2:])
        mean_suffix = f"_mean_{value_suffix}"
        roi_ids = []
        for col in header[1:]:
            if col.startswith("ROI") and col.endswith(mean_suffix):
                roi_ids.append(col[len("ROI"):-len(mean_suffix)])
        if not roi_ids:
            raise ValueError(f"no ROI {value_suffix} columns found in header")

        data = {"t_unit": t_unit, "value_kind": value_suffix,
                "rois": {roi_id: {"t": [], "mean": [], "std": []} for roi_id in roi_ids}}
        for row in rows:
            if not row:
                continue
            t = float(row[0])
            col_idx = 1
            for roi_id in roi_ids:
                mean_raw = row[col_idx] if col_idx < len(row) else ""
                std_raw = row[col_idx + 1] if col_idx + 1 < len(row) else ""
                data["rois"][roi_id]["t"].append(t)
                data["rois"][roi_id]["mean"].append(float(mean_raw) if mean_raw != "" else float("nan"))
                data["rois"][roi_id]["std"].append(float(std_raw) if std_raw != "" else float("nan"))
                col_idx += 2
        return data

    def _parse_plot_data_csv(self, path):
        """Reads lifetime_o2_rate_plot_data.csv (prtl.py's
        _write_combined_plot_csv): ROI, Measurement #, t (<unit>), Lifetime
        (\u00b5s), O2 (<unit>), Lifetime rate, O2 rate - one row per (ROI,
        measurement). Only what the Mean Lifetime/O2 plot needs is taken:
        time, measurement number, and the lifetime/O2 values. It has no
        standard deviations, so those come back as NaN (no error bars from
        this file alone - lifetime_o2_vs_time.csv, when it's alongside,
        supplies them; see _merge_all_measurements). Prefers O2 when any
        of it is present, like the other readers."""
        with open(path, newline="") as f:
            reader = csv.reader(f, delimiter="\t")
            header = next(reader)
            rows = list(reader)
        if len(header) < 5 or header[0] != "ROI" or not header[1].startswith("Measurement"):
            raise ValueError("unrecognized header - not a PRTLS-written lifetime_o2_rate_plot_data.csv")
        t_header = header[2]
        t_unit = self._normalize_t_unit(t_header[t_header.find("(") + 1:t_header.find(")")] if "(" in t_header else "seconds")
        nan = float("nan")
        by_roi = {}
        any_o2 = False
        for row in rows:
            if not row or len(row) < 5:
                continue
            roi_name = row[0]
            roi_id = roi_name[len("ROI "):] if roi_name.startswith("ROI ") else roi_name
            entry = by_roi.setdefault(roi_id, {"t": [], "meas": [], "lt": [], "o2": []})
            entry["t"].append(float(row[2]))
            entry["meas"].append(float(row[1]) if row[1] != "" else None)
            entry["lt"].append(float(row[3]) if row[3] != "" else nan)
            if row[4] != "":
                any_o2 = True
            entry["o2"].append(float(row[4]) if row[4] != "" else nan)
        if not by_roi:
            raise ValueError("no data rows found")
        key = "o2" if any_o2 else "lt"
        return {"t_unit": t_unit, "value_kind": "pO2" if any_o2 else "lifetime",
                "rois": {roi_id: {"t": e["t"], "mean": e[key], "std": [nan] * len(e["t"]), "meas": e["meas"]}
                         for roi_id, e in by_roi.items()}}

    def _parse_blocks_csv(self, path):
        """Reads lifetime_o2_blocks.csv (prtl.py's _write_blocks_csv): for
        every ROI, measurement and block of the ROI's pixels, the block's
        pixel count and its mean lifetime and O2. Returns {roi_id: {"t",
        "meas": arrays over the measurements, in time order; "W", "lt", "o2":
        (blocks x measurements) arrays}} - W the number of pixels, lt/o2 the
        block means (NaN where there are none)."""
        with open(path, newline="") as f:
            reader = csv.reader(f, delimiter="\t")
            header = next(reader)
            if len(header) < 7 or header[0] != "ROI" or header[3] != "Block":
                raise ValueError("unrecognized header - not a PRTLS-written lifetime_o2_blocks.csv")
            per_roi = {}
            for row in reader:
                if len(row) < 7:
                    continue
                roi_id = row[0][len("ROI "):] if row[0].startswith("ROI ") else row[0]
                entry = per_roi.setdefault(roi_id, {"points": {}, "n_blocks": 0})
                point = entry["points"].setdefault(
                    (row[1], row[2]), {"t": float(row[2]), "meas": float(row[1]) if row[1] != "" else float("nan"), "cells": []})
                b = int(row[3]) - 1
                point["cells"].append((b, float(row[4]), float(row[5]), float(row[6]) if row[6] != "" else float("nan")))
                entry["n_blocks"] = max(entry["n_blocks"], b + 1)
        out = {}
        for roi_id, entry in per_roi.items():
            points = sorted(entry["points"].values(), key=lambda p: p["t"])
            n_blocks, n_points = entry["n_blocks"], len(points)
            W = np.zeros((n_blocks, n_points))
            lt = np.full((n_blocks, n_points), np.nan)
            o2 = np.full((n_blocks, n_points), np.nan)
            for j, point in enumerate(points):
                for b, pixels, lt_mean, o2_mean in point["cells"]:
                    W[b, j], lt[b, j], o2[b, j] = pixels, lt_mean, o2_mean
            out[roi_id] = {"t": np.array([p["t"] for p in points]), "meas": np.array([p["meas"] for p in points]),
                           "W": W, "lt": lt, "o2": o2}
        if not out:
            raise ValueError("no data rows found")
        return out

    @staticmethod
    def _attach_blocks(data, blocks):
        """Gives each ROI series of `data` its per-block values, lined up
        with the series' own points (matched by time, to within the rounding
        the files were written with). A point with no matching block data
        gets NaN, which makes any window containing it fall back to the
        older error estimate (see _block_bootstrap_std). The blocks' values
        are the lifetime or the O2, whichever this dataset is showing."""
        kind = data.get("value_kind")
        for roi_id, roi_data in data["rois"].items():
            b = blocks.get(roi_id)
            ts = np.asarray(roi_data["t"], dtype=float)
            if b is None or len(ts) == 0 or len(b["t"]) == 0:
                continue
            bt = b["t"]
            pos = np.searchsorted(bt, ts)
            left = np.clip(pos - 1, 0, len(bt) - 1)
            right = np.clip(pos, 0, len(bt) - 1)
            nearest = np.where(np.abs(bt[left] - ts) <= np.abs(bt[right] - ts), left, right)
            matched = np.abs(bt[nearest] - ts) <= np.maximum(1e-3, 1e-4 * np.abs(ts))
            if not matched.any():
                continue
            source = b["o2"] if kind == "pO2" else b["lt"]
            roi_data["blocks"] = {
                "W": np.where(matched[None, :], b["W"][:, nearest], np.nan),
                "V": np.where(matched[None, :], source[:, nearest], np.nan),
            }

    def _parse_long_csv(self, path):
        """Reads the OTHER data format this app can write -
        lifetime_o2_vs_time.csv, from PRTLS's own "Save" (import-for-
        processing) button (prtl.py's _export_plot_data_tables) - one row
        per (ROI, timepoint) pair instead of one row per timepoint with a
        pair of columns per ROI: ROI,t (<unit>),Lifetime mean (\u00b5s),
        Lifetime std (\u00b5s),O2 mean (<unit>),O2 std (<unit>). Prefers O2
        data when any of it is actually present (non-empty), the same as
        the wide-format o2_vs_time_data.csv path - but unlike that path,
        this single file always has both lifetime and O2 columns
        together, so a run with no calibration active still has an O2
        column here, just entirely empty; falling back to the lifetime
        columns in that case is what actually allows non-O2-calibrated
        data to be imported at all, rather than rejecting the whole file
        for "no ROI O2 columns found" the way the older wide-format
        parser above does when o2_vs_time_data.csv was never written."""
        with open(path, newline="") as f:
            reader = csv.reader(f, delimiter="\t")
            header = next(reader)
            rows = list(reader)
        if len(header) < 6 or header[0] != "ROI":
            raise ValueError("unrecognized header - not a PRTLS-written lifetime_o2_vs_time.csv")
        t_header = header[1]
        t_unit = self._normalize_t_unit(t_header[t_header.find("(") + 1:t_header.find(")")] if "(" in t_header else "seconds")

        by_roi = {}
        any_o2 = False
        for row in rows:
            if not row or len(row) < 6:
                continue
            roi_name = row[0]
            roi_id = roi_name[len("ROI "):] if roi_name.startswith("ROI ") else roi_name
            t = float(row[1])
            lt_mean = float(row[2]) if row[2] != "" else float("nan")
            lt_std = float(row[3]) if row[3] != "" else float("nan")
            o2_mean_raw, o2_std_raw = row[4], row[5]
            if o2_mean_raw != "":
                any_o2 = True
            entry = by_roi.setdefault(roi_id, {"t": [], "lt_mean": [], "lt_std": [], "o2_mean": [], "o2_std": []})
            entry["t"].append(t)
            entry["lt_mean"].append(lt_mean)
            entry["lt_std"].append(lt_std)
            entry["o2_mean"].append(float(o2_mean_raw) if o2_mean_raw != "" else float("nan"))
            entry["o2_std"].append(float(o2_std_raw) if o2_std_raw != "" else float("nan"))
        if not by_roi:
            raise ValueError("no data rows found")

        value_kind = "pO2" if any_o2 else "lifetime"
        mean_key, std_key = ("o2_mean", "o2_std") if any_o2 else ("lt_mean", "lt_std")
        data = {"t_unit": t_unit, "value_kind": value_kind, "rois": {}}
        for roi_id, entry in by_roi.items():
            data["rois"][roi_id] = {"t": entry["t"], "mean": entry[mean_key], "std": entry[std_key]}
        return data

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    def _set_measurement_selectable(self, name, selectable):
        idx = self.measurement_data_cb.findText(name)
        if idx < 0:
            return
        model = self.measurement_data_cb.model()
        item = model.item(idx)
        if item is None:
            return
        if selectable:
            item.setFlags(item.flags() | Qt.ItemIsEnabled)
            item.setData(None, Qt.ForegroundRole)  # back to the combo box's normal (enabled) text color
        else:
            item.setFlags(item.flags() & ~Qt.ItemIsEnabled)
            # Qt's own default disabled-item color is close enough to the
            # normal one on some styles/palettes that it's only obviously
            # different once actually hovered - setting an explicitly dark/
            # grey foreground keeps it visually dark all the time, matching
            # what "not selectable" should signal at a glance, not just on hover
            item.setForeground(QColor(140, 140, 140))

    def _plot_measurement(self, name, clear_first):
        """Adds one measurement's O2 data to the Mean Lifetime/O2 Plot -
        clearing everything else first if clear_first (Plot Exclusively),
        or layering on top of whatever's already there otherwise (Add to
        Plot). ROI keys are namespaced with the measurement's own name
        (rather than the bare ROI id), so two different measurements that
        each have e.g. a "1" ROI don't collide into a single merged
        series - and each measurement's own ROI color index continues on
        from however many series are already plotted, so different
        measurements' lines don't reuse the same colors either."""
        data = self.loaded_data[name]
        self.prtls_plot_canvas.ylabel = f"O2 ({self.po2_unit})" if data.get("value_kind", "pO2") == "pO2" else "Lifetime (\u00b5s)"
        if clear_first:
            self.prtls_plot_canvas.reset(data["t_unit"])
        self._add_measurement_series(name, len(self.prtls_plot_canvas.series))
        self.prtls_plot_canvas.redraw_now()
        if name not in self._plotted_measurements:
            self._plotted_measurements.append(name)
        self._set_measurement_selectable(name, False)

    def _add_measurement_series(self, name, start_index):
        """Puts every ROI of one loaded measurement on the plot, x being
        whatever the plot's x-axis currently shows (time, or measurement
        number - see _set_x_mode). Each series also keeps BOTH versions of
        its x ("time" and "meas") alongside what's drawn: the analysis
        tools always calculate in real time however the axis is displayed
        (see _compute_tool_results), and switching the axis needs both.
        Doesn't redraw - callers do, once, after all their points are in."""
        data = self.loaded_data[name]
        for i, (roi_id, roi_data) in enumerate(data["rois"].items()):
            key = f"{name} ROI{roi_id}"
            xs = roi_data["meas"] if self._x_mode == "measurement" else roi_data["t"]
            for x, mean, std in zip(xs, roi_data["mean"], roi_data["std"]):
                self.prtls_plot_canvas.add_point(key, start_index + i, x, mean, data["t_unit"], std_value=std, redraw=False)
            entry = self.prtls_plot_canvas.series.get(key)
            if entry is not None:
                entry["time"] = list(roi_data["t"])
                entry["meas"] = list(roi_data["meas"])
                entry["blocks"] = roi_data.get("blocks")  # per-block values lined up with the points above, if the run was saved with them - see _block_bootstrap_std

    def _rebuild_plot_from_plotted_measurements(self):
        """Replots self._plotted_measurements from scratch, in order -
        used by Clear, which removes the most recently added measurement
        but has no way to un-plot just its own points otherwise, given
        TimeSeriesCanvas has no per-series removal of its own - and by
        switching the x-axis between time and measurement number."""
        self._plotted_measurements = [n for n in self._plotted_measurements if n in self.loaded_data]  # data that has since gone can't be replotted
        if not self._plotted_measurements:
            self.prtls_plot_canvas.reset(self.prtls_plot_canvas.time_unit)
            return
        first_data = self.loaded_data[self._plotted_measurements[0]]
        self.prtls_plot_canvas.ylabel = f"O2 ({self.po2_unit})" if first_data.get("value_kind", "pO2") == "pO2" else "Lifetime (\u00b5s)"
        self.prtls_plot_canvas.reset(first_data["t_unit"])
        for name in self._plotted_measurements:
            self._add_measurement_series(name, len(self.prtls_plot_canvas.series))
        self.prtls_plot_canvas.redraw_now()

    # ------------------------------------------------------------------
    # x-axis: time or measurement number (Mean Lifetime/O2 Plot)
    # ------------------------------------------------------------------
    def _convert_x(self, x, from_mode, to_mode):
        """x on the plot's current axis (from_mode), re-expressed on the
        other one - interpolated along the first plotted series, whose
        time and measurement number are both known at every point (and both
        increase together). x unchanged if nothing is plotted."""
        if from_mode == to_mode:
            return x
        for data in self.prtls_plot_canvas.series.values():
            if data.get("time") and data.get("meas") and len(data["time"]) == len(data["meas"]) >= 1:
                frm, to = (data["time"], data["meas"]) if from_mode == "time" else (data["meas"], data["time"])
                return float(np.interp(x, frm, to))
        return x

    def _x_to_time(self, x):
        """A position on the plot's current x-axis as a real time."""
        return self._convert_x(x, self._x_mode, "time")

    def _set_x_mode(self, new_mode):
        """Switches the Mean Lifetime/O2 Plot's x-axis between "time" and
        "measurement" (the measurement number). Purely a change of how the
        data is DISPLAYED: the analysis windows are carried over to the
        same measurements on the new axis, and every calculation keeps
        using real time (see _compute_tool_results) - so a rate is per
        second (or minute, hour) whichever way the axis is drawn, and
        switching never changes a number, only where it's placed."""
        if new_mode == self._x_mode:
            return
        old_mode = self._x_mode
        carried = [[self._convert_x(x, old_mode, new_mode) for x in win["x"]] for win in self._windows]
        self._x_mode = new_mode
        label = "Measurement #" if new_mode == "measurement" else None
        for c in [self.prtls_plot_canvas] + list(self.prtls_plot_canvas._mirrors):
            c.xlabel_override = label
            c.integer_x_ticks = (new_mode == "measurement")
        self._rebuild_plot_from_plotted_measurements()
        for win, xs in zip(self._windows, carried):
            win["x"] = list(xs)
        self.window_left_lbl.setText("n\u2081:" if new_mode == "measurement" else "t\u2081:")
        self.window_right_lbl.setText("n\u2082:" if new_mode == "measurement" else "t\u2082:")
        self._redraw_all_windows()
        self._sync_x_spinboxes()

    def _on_plot_exclusively_clicked(self):
        name = self.measurement_data_cb.currentText()
        if not name or name not in self.loaded_data:
            self._show_message("No measurement selected",
                                "Import a PRTLS run's main folder first, then pick a measurement to plot.")
            return
        for m in self._plotted_measurements:
            self._set_measurement_selectable(m, True)
        self._plotted_measurements = []
        # new data - any analysis window(s) from before no longer mean
        # anything here; re-anchor to a single fresh window on the new
        # data if a tool is currently active, otherwise just clear
        self._windows = []
        self._selected_window_idx = None
        self._plot_measurement(name, clear_first=True)
        if self.active_tool is not None:
            self._add_window()
        else:
            self._redraw_all_windows()
        self._sync_x_spinboxes()
        self._select_next_dataset()

    def _on_add_to_plot_clicked(self):
        name = self.measurement_data_cb.currentText()
        if not name or name not in self.loaded_data:
            self._show_message("No measurement selected",
                                "Import a PRTLS run's main folder first, then pick a measurement to plot.")
            return
        if name in self._plotted_measurements:
            return  # shouldn't be reachable (its dropdown entry is disabled), but defensive
        self._plot_measurement(name, clear_first=False)
        self._redraw_all_windows()
        self._sync_x_spinboxes()
        self._select_next_dataset()

    def _on_clear_clicked(self):
        if not self._plotted_measurements:
            return
        last = self._plotted_measurements.pop()
        self._set_measurement_selectable(last, True)
        self._rebuild_plot_from_plotted_measurements()
        self._redraw_all_windows()

    def _on_clear_all_clicked(self):
        if not self._plotted_measurements:
            return
        self._empty_plot()

    def _empty_plot(self):
        """Takes everything off the Mean Lifetime/O2 plot - its lines, the
        analysis windows, and the tool selection that needs a window - while
        leaving the imported data itself alone."""
        for name in self._plotted_measurements:
            self._set_measurement_selectable(name, True)
        self._plotted_measurements = []
        self.prtls_plot_canvas.reset(self.prtls_plot_canvas.time_unit)
        self._windows = []
        self._selected_window_idx = None
        self._redraw_all_windows()
        self._auto_uncheck_tool_if_no_windows()

    def _on_clear_data_clicked(self):
        """Removes the selected measurement's data. If it's on the plot, its
        lines come off too (anything else plotted stays; if it was the only
        thing plotted, the plot is emptied like Clear All Plots does)."""
        name = self.measurement_data_cb.currentText()
        if not name or name not in self.loaded_data:
            return
        was_plotted = name in self._plotted_measurements
        if was_plotted:
            self._plotted_measurements.remove(name)
        del self.loaded_data[name]
        self.measurement_data_cb.removeItem(self.measurement_data_cb.findText(name))
        if was_plotted:
            if self._plotted_measurements:
                self._rebuild_plot_from_plotted_measurements()
                self._redraw_all_windows()
            else:
                self._empty_plot()
        self._select_next_dataset(from_current=True)

    def _on_clear_all_data_clicked(self):
        """Removes every imported measurement's data, and empties the plot
        with it (the plot would otherwise be left showing data that no
        longer exists)."""
        self._empty_plot()
        self.loaded_data = {}
        self.measurement_data_cb.clear()  # back to its "Measurement Data" placeholder

    def _select_next_dataset(self, from_current=False):
        """Moves the Measurement Data dropdown on to the next dataset in line
        that can still be plotted (not already on the plot), wrapping round
        to the start if there's none after the current one - so the next
        Plot Exclusively/Add to Plot is one click away. from_current: the
        current item itself counts too (used after Clear Data, when the
        dropdown has already moved onto the neighbour of the removed one).
        Stays where it is when nothing is left to plot."""
        cb = self.measurement_data_cb
        n = cb.count()
        if n == 0:
            return
        model = cb.model()

        def plottable(i):
            item = model.item(i)
            return item is not None and bool(item.flags() & Qt.ItemIsEnabled)

        cur = max(cb.currentIndex(), 0)
        start = cur if from_current else cur + 1
        for i in list(range(start, n)) + list(range(0, start)):
            if i < n and plottable(i):
                cb.setCurrentIndex(i)
                return

    def _auto_uncheck_tool_if_no_windows(self):
        """If every analysis window has just been removed (Clear All, or
        Delete Window taking the last one) while a Finite Difference/
        Slope/Integral/Mean tool is still checked, uncheck it too - a
        checked tool with nothing left to compute from is a dangling
        state, not a useful one. Goes through the checkbox itself (not
        setting self.active_tool directly) so _on_tool_toggled's own
        cleanup logic runs exactly as it would from a manual click."""
        if self._windows:
            return
        for ckb, name in self._tool_checkboxes:
            if ckb.isChecked():
                ckb.setChecked(False)
                break

    # ------------------------------------------------------------------
    # Finite Difference / Slope / Integral / Mean analysis windows
    # ------------------------------------------------------------------
    def _get_current_plot_xvalues(self):
        # union across EVERY plotted series, not just the first one -
        # magnetic window-edge snapping (see _on_canvas_motion) needs
        # every measurement's own timepoints once more than one has been
        # layered on via Add to Plot, not just whichever happened to be
        # plotted first
        series = self.prtls_plot_canvas.series
        if not series:
            return []
        xs = set()
        for data in series.values():
            xs.update(data["t"])
        return sorted(xs)

    def _next_window_color(self):
        return self._WINDOW_COLORS[len(self._windows) % len(self._WINDOW_COLORS)]

    def _add_window(self):
        """Adds one new analysis window. The first window ever added spans
        the full current data range (matching the old single-window
        behavior); every one after that always takes its WIDTH from the
        most recently added window, placed right after it with a gap of
        half that width - unless that would run past the right edge of
        the current view, in which case there's no room for it to be
        distinguishable from the previous one anyway, so it's placed
        directly on top of it instead (drawn last, so it renders above)."""
        xs = self._get_current_plot_xvalues()
        if not xs:
            return
        if not self._windows:
            new_x = [xs[0], xs[-1]]
        else:
            prev_start, prev_end = sorted(self._windows[-1]["x"])
            width = prev_end - prev_start
            xlim = self.prtls_plot_canvas.axes.get_xlim()
            candidate_start = prev_end + width / 2.0
            candidate_end = candidate_start + width
            if candidate_end <= xlim[1]:
                new_x = [candidate_start, candidate_end]
            else:
                new_x = [prev_start, prev_end]  # no room left in view - overlap instead
        self._windows.append({"x": new_x, "color": self._next_window_color(), "artists": []})
        self._selected_window_idx = len(self._windows) - 1

    def _on_add_window_clicked(self):
        if self.active_tool is None:
            self._show_message("No analysis tool active",
                                "Select Finite Difference, Slope, Integral, or Mean first.")
            return
        self._add_window()
        self._redraw_all_windows()
        self._sync_x_spinboxes()

    def _on_delete_window_clicked(self):
        if not self._windows:
            return
        self._clear_all_window_artists()  # remove the artists from the axes FIRST, while self._windows still references them - same reasoning as _on_tool_toggled's own uncheck-all-windows fix
        removed = self._windows.pop()
        if self._selected_window_idx is not None:
            if self._selected_window_idx >= len(self._windows):
                self._selected_window_idx = len(self._windows) - 1 if self._windows else None
        self._redraw_all_windows()
        self._sync_x_spinboxes()
        self._auto_uncheck_tool_if_no_windows()

    def _on_tool_toggled(self, tool_name, checked):
        if checked:
            # mimics an exclusive button group (switching straight from one
            # tool to another), while still allowing the checkbox that's
            # already checked to be clicked again to uncheck it - which an
            # actual exclusive QButtonGroup would not allow
            for ckb, name in self._tool_checkboxes:
                if name != tool_name and ckb.isChecked():
                    ckb.blockSignals(True)
                    ckb.setChecked(False)
                    ckb.blockSignals(False)
            self.active_tool = tool_name
            if not self._windows:
                self._add_window()
        else:
            self.active_tool = None
            self._clear_all_window_artists()  # remove the artists from the axes FIRST, while self._windows still references them - clearing the list before this would leave them orphaned on the plot, never actually removed (the bug being fixed here)
            self._windows = []
            self._selected_window_idx = None
        self._redraw_all_windows()
        self._sync_x_spinboxes()

    def _clear_all_window_artists(self):
        for win in self._windows:
            for artist in win.get("artists", []):
                try:
                    artist.remove()
                except Exception:
                    pass
            win["artists"] = []

    def _redraw_all_windows(self):
        self._clear_all_window_artists()
        ax = self.prtls_plot_canvas.axes
        if self.active_tool is not None:
            for win in self._windows:
                x0, x1 = win["x"]
                xmin, xmax = sorted((x0, x1))
                color = win["color"]
                line0 = ax.axvline(x0, color=color, linewidth=2.5, zorder=10)
                line1 = ax.axvline(x1, color=color, linewidth=2.5, zorder=10)
                span = ax.axvspan(xmin, xmax, color=color, alpha=0.15, zorder=1)
                win["artists"] = [line0, line1, span]
        self.prtls_plot_canvas.draw()

    def _compute_tool_values_for_range(self, x0, x1):
        """Returns {roi_id: result} for the currently active tool over the
        given [x0, x1] range (using the actual data points that fall
        inside it), or None if there's no active tool. A result is one
        number per ROI for Mean/Slope/Integral, but a list of (time, rate)
        pairs - one per data point in the window - for Finite Difference;
        use _result_points() to read either form uniformly. x0/x1 are
        positions on the plot's current x-axis (time or measurement
        number); see _compute_tool_results."""
        results, _ = self._compute_tool_results(x0, x1)
        return results

    def _compute_tool_results(self, x0, x1):
        """(results, stds) for the active tool over the window [x0, x1],
        both {roi_id: ...} in the same form (see _compute_tool_values_for_range
        for what a result looks like; a std has the same shape, holding
        each value's standard deviation) - or (None, None) with no tool.

        The window's edges (x0, x1) and the points inside it are on the
        plot's DISPLAYED axis, but the arithmetic is always done on each
        point's real time (kept in the series as "time", falling back to the
        displayed x where a series has none) - so with the axis showing
        measurement numbers, a rate still comes out per unit of time, not
        per measurement.

        ERROR PROPAGATION. What the plotted per-point std is matters here:
        it is the spread of the pixel values across the ROI (np.nanstd over
        the ROI at that time point; for O2, that spread carried through the
        calibration) - a description of the ROI's heterogeneity, NOT the
        uncertainty of its mean. The std of a result is therefore defined
        the same way: what you would get by calculating the quantity for
        every pixel separately and taking the spread across the ROI.

        Only the per-point spreads are available here (not the pixels), and
        they can't be split into the part that is independent between time
        points (pixel noise) and the part that is the same at every time
        point (static structure in the ROI). So the std is the largest one
        consistent with ANY non-negative correlation between time points,
        for a result  sum_i c_i * y_i  (see _bounded_std):
            std = sqrt( (sum over c_i>0 of c_i s_i)^2 + (sum over c_i<0 of |c_i| s_i)^2 )
        i.e. points that push the result the same way add up directly (static
        structure doesn't average away), points that push it opposite ways
        add in quadrature (static structure cancels in a difference, so only
        independent noise survives). Consequences:
          Mean       the mean of the plotted stds in the window - NOT s/sqrt(n):
                     averaging n points reduces independent noise but not
                     the ROI's spread, and an std that shrank with n would
                     claim precision the data doesn't show.
          Integral   the integral of the plotted std band (sum of w_i s_i).
          Slope      hypot(s_first, s_last) / dt  - exact for independent noise.
          Finite Diff.  the same rule on np.gradient's weights at each point.
        Never an underestimate for independent noise, static structure, or
        any mix of the two (checked by simulating ROIs of pixels against
        the per-pixel std); an overestimate - by at most sqrt(n) for Mean/
        Integral - when the spread is pure independent noise. NOT covered:
        structure that reverses sign over the window (negatively
        correlated time points). NaN (so: no error bar) whenever a std it
        needs is itself missing.

        BLOCK BOOTSTRAP (preferred, used whenever the run was saved with
        lifetime_o2_blocks.csv and every point of the window has its block
        data). The rule above has to assume the worst because it only has
        each point's spread. With the ROI's per-block values the paired
        calculation can be done properly: the blocks are resampled with
        replacement (BOOTSTRAP_DRAWS times), each draw's ROI-mean curve is
        rebuilt from the resampled blocks (pixel-count weighted, exactly how
        the ROI mean is formed), and the tool is applied to it. The std of
        the result over the draws is the std reported. A block is followed
        through time, so structure that is the same at every time point
        cancels in a difference exactly as it does in the real data - and
        the independent noise of the pixels averages down over the blocks.
        What it measures: how much the value would change had a different
        selection of the ROI's blocks been averaged (its spatial sampling
        error, including noise). For a CHANGE (Slope, Finite Difference) the
        static structure of the ROI cancels, so this is small and mostly
        noise plus any real difference in kinetics between regions; for a
        LEVEL (Mean, Integral) it is the standard error of the ROI's mean
        across its blocks - dominated by how heterogeneous the ROI is, since
        the structure does not cancel there. What it does NOT include: the calibration's
        uncertainty, the choice of window, or variation between samples.
        """
        if self.active_tool is None:
            return None, None
        x0, x1 = sorted((x0, x1))
        results, stds = {}, {}
        methods = set()  # how each ROI's std was obtained - see self._last_std_method
        for roi_id, data in self.prtls_plot_canvas.series.items():
            n_total = len(data["t"])
            times = data.get("time") or data["t"]
            raw_std = data.get("std") or [None] * n_total
            pts = sorted(
                ((x, tm, y, sd, i) for i, (x, tm, y, sd) in enumerate(zip(data["t"], times, data["y"], raw_std))
                 if x0 - 1e-9 <= x <= x1 + 1e-9 and y is not None and not (isinstance(y, float) and np.isnan(y))),
                key=lambda p: p[0],
            )
            # Mean is meaningful from a single point (it's just that
            # point), unlike the other three tools which all genuinely
            # need a start AND an end point to mean anything - so it gets
            # its own, looser minimum rather than sharing the others'
            # "at least 2" guard
            if len(pts) < 1 or (len(pts) < 2 and self.active_tool != "mean"):
                continue
            xs_ = np.array([p[1] for p in pts], dtype=float)  # real time
            ys_ = np.array([p[2] for p in pts], dtype=float)
            sd_ = np.array([float("nan") if p[3] is None else p[3] for p in pts], dtype=float)
            boot = self._block_bootstrap_std(data.get("blocks"), [p[4] for p in pts], xs_, self.active_tool)
            methods.add("block bootstrap" if boot is not None else "pixel spread")
            if self.active_tool == "finite_difference":
                # one rate PER POINT in the window (not one number for the
                # whole window): central differences between neighbouring
                # points inside the window, one-sided at its two edges -
                # numpy.gradient, which also handles unevenly spaced
                # timepoints. Stored as (time, rate) pairs so each value keeps
                # the time it belongs to (see _result_points).
                with np.errstate(divide="ignore", invalid="ignore"):
                    rates = np.gradient(ys_, xs_)
                    rate_sd = self._gradient_std(xs_, sd_)
                if boot is not None:
                    rate_sd = boot
                results[roi_id] = [(float(x), float(r)) for x, r in zip(xs_, rates)]
                stds[roi_id] = [(float(x), float(v)) for x, v in zip(xs_, rate_sd)]
            elif self.active_tool == "slope":
                dx = xs_[-1] - xs_[0]
                results[roi_id] = float((ys_[-1] - ys_[0]) / dx) if dx != 0 else float("nan")
                stds[roi_id] = float(np.hypot(sd_[0], sd_[-1]) / abs(dx)) if dx != 0 else float("nan")
                if boot is not None:
                    stds[roi_id] = float(boot)
            elif self.active_tool == "integral":
                results[roi_id] = self._trapezoidal_integral(list(xs_), list(ys_))
                stds[roi_id] = self._integral_std(xs_, sd_)
                if boot is not None:
                    stds[roi_id] = float(boot)
            elif self.active_tool == "mean":
                results[roi_id] = float(np.mean(ys_))
                stds[roi_id] = self._bounded_std(np.full(len(ys_), 1.0 / len(ys_)), sd_)
                if boot is not None:
                    stds[roi_id] = float(boot)
        self._last_std_method = ("block bootstrap" if methods == {"block bootstrap"}
                                 else "pixel spread" if methods == {"pixel spread"} or not methods
                                 else "block bootstrap where available, otherwise pixel spread")
        return results, stds

    BOOTSTRAP_DRAWS = 1000

    @classmethod
    def _block_bootstrap_std(cls, blocks, cols, xs, tool):
        """The std of the active tool's result over the window, by
        resampling the ROI's blocks (see _compute_tool_results, BLOCK
        BOOTSTRAP): a number (Slope/Integral/Mean) or an array with one std
        per point (Finite Difference) - or None whenever it can't be done,
        which makes the caller use the pixel-spread rule instead: no block
        data for this series, a point of the window without any, fewer than
        4 usable blocks, or a window of fewer than 2 points for a tool that
        needs them. `cols` are the series indices of the window's points
        (in the order of `xs`, their real times). Seeded, so the same
        window always gives the same number."""
        if blocks is None or len(cols) < 1 or tool not in ("finite_difference", "slope", "integral", "mean"):
            return None
        if tool != "mean" and len(cols) < 2:
            return None
        W_all, V_all = blocks["W"], blocks["V"]
        cols = np.asarray(cols, dtype=int)
        if cols.max() >= W_all.shape[1]:
            return None
        W, V = W_all[:, cols], V_all[:, cols]
        if not np.isfinite(W).all():
            return None  # a point of the window has no block data
        usable = np.all((W == 0) | np.isfinite(V), axis=1)
        if usable.sum() < 4:
            return None
        W, V = W[usable], V[usable]
        if np.any(W.sum(axis=0) <= 0):
            return None
        WV = np.where(W > 0, W * V, 0.0)
        n_blocks = W.shape[0]
        rng = np.random.default_rng(20240607)
        counts = rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=cls.BOOTSTRAP_DRAWS).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            y = (counts @ WV) / (counts @ W)  # (draws, points): the ROI-mean curve of each draw
            xs = np.asarray(xs, dtype=float)
            if tool == "mean":
                q = y.mean(axis=1)
            elif tool == "slope":
                dx = xs[-1] - xs[0]
                if dx == 0:
                    return None
                q = (y[:, -1] - y[:, 0]) / dx
            elif tool == "integral":
                dx = np.diff(xs)
                w = np.zeros(len(xs))
                w[:-1] += dx / 2.0
                w[1:] += dx / 2.0
                q = y @ w
            else:
                q = np.gradient(y, xs, axis=1)
            sd = np.nanstd(q, axis=0, ddof=1)
        if not np.all(np.isfinite(sd)):
            return None
        return sd

    @staticmethod
    def _bounded_std(weights, sds):
        """The largest standard deviation of sum_i weights[i]*y_i, given each
        y_i's standard deviation sds[i], over every correlation between the
        y_i that is non-negative (the time points of one ROI share the same
        pixels, so their spreads can only be positively related - see
        _compute_tool_results). Each correlation term c_i*c_j*rho*s_i*s_j is
        largest at rho=1 when the weights share a sign and at rho=0 when
        they don't, so the maximum is
            sqrt( (sum of positive c_i*s_i)^2 + (sum of |negative c_i|*s_i)^2 )
        - which is plain quadrature for a two-point difference, and the
        straight sum for a mean or integral. NaN if a std with a non-zero
        weight is missing."""
        w = np.asarray(weights, dtype=float)
        s = np.asarray(sds, dtype=float)
        if np.any(np.isnan(s[w != 0])):
            return float("nan")
        pos = np.sum(w[w > 0] * s[w > 0])
        neg = np.sum(-w[w < 0] * s[w < 0])
        return float(np.hypot(pos, neg))

    @staticmethod
    def _gradient_std(x, sd):
        """The std of each value np.gradient(y, x) returns (see
        _bounded_std for the rule). np.gradient is a fixed linear
        combination of neighbouring points: one-sided (y1-y0)/dx at the two
        ends, and for the points between the second-order formula for
        uneven spacing with weights a, b, c on the previous, this and next
        point."""
        n = len(x)
        sd = np.asarray(sd, dtype=float)
        dx = np.diff(x)
        out = np.empty(n)
        out[0] = np.hypot(sd[0], sd[1]) / dx[0]
        out[-1] = np.hypot(sd[-2], sd[-1]) / dx[-1]
        if n > 2:
            dx1, dx2 = dx[:-1], dx[1:]
            weights = np.stack([-dx2 / (dx1 * (dx1 + dx2)),
                                (dx2 - dx1) / (dx1 * dx2),
                                dx1 / (dx2 * (dx1 + dx2))])
            terms = np.stack([sd[:-2], sd[1:-1], sd[2:]]) * weights
            terms = np.where(weights == 0, 0.0, terms)  # a zero weight (equal spacing's middle one) doesn't need that point's std
            pos = np.where(terms > 0, terms, 0.0).sum(axis=0)
            neg = np.where(terms < 0, -terms, 0.0).sum(axis=0)
            inner = np.hypot(pos, neg)
            inner[np.isnan(terms).any(axis=0)] = np.nan
            out[1:-1] = inner
        return out

    @staticmethod
    def _integral_std(x, sd):
        """The std of the trapezoidal integral over points x: it is
        sum(w_i*y_i) with the trapezoid weights (half the gap either side
        of each point), all non-negative - so, by _bounded_std, the integral
        of the std band."""
        dx = np.diff(x)
        w = np.zeros(len(x))
        w[:-1] += dx / 2.0
        w[1:] += dx / 2.0
        return PRTLAnalysisController._bounded_std(w, sd)

    @staticmethod
    def _result_points(value):
        """One ROI's stored result as a list of (x_or_None, y) pairs,
        whichever form it was stored in: a plain number (Mean/Slope/
        Integral - a single value, no x of its own) or a list of (x, y)
        pairs (Finite Difference - one per data point in the window)."""
        if isinstance(value, (list, tuple)):
            return [(x, y) for x, y in value]
        return [(None, value)]

    @classmethod
    def _result_stds(cls, entry, roi_id, n):
        """The standard deviations belonging to one ROI's stored result
        (see _result_points), as a list of exactly n numbers - NaN where
        there's none (an entry cached without any, or that ROI missing from
        them), which the plot simply doesn't draw an error bar for."""
        raw = (entry.get("results_std") or {}).get(roi_id)
        stds = [sd for _, sd in cls._result_points(raw)] if raw is not None else []
        return (stds + [float("nan")] * n)[:n]

    def _compute_tool_values(self):
        """_compute_tool_values_for_range for the currently SELECTED window
        (self._selected_window_idx) - kept as its own method since this is
        what "Add to O2 Activity Data" acts on."""
        if self.active_tool is None or self._selected_window_idx is None:
            return None
        if not (0 <= self._selected_window_idx < len(self._windows)):
            return None
        x0, x1 = self._windows[self._selected_window_idx]["x"]
        return self._compute_tool_values_for_range(x0, x1)

    def _compute_tool_results_for_selected_window(self):
        """(results, stds) - like _compute_tool_values but also the
        standard deviations (see _compute_tool_results)."""
        if self.active_tool is None or self._selected_window_idx is None:
            return None, None
        if not (0 <= self._selected_window_idx < len(self._windows)):
            return None, None
        x0, x1 = self._windows[self._selected_window_idx]["x"]
        return self._compute_tool_results(x0, x1)

    @staticmethod
    def _trapezoidal_integral(xs, ys):
        # not np.trapz/np.trapezoid - the former was removed and the latter
        # added in different numpy versions, so a tiny manual implementation
        # sidesteps that entirely rather than chasing whichever name a given
        # numpy version happens to use
        total = 0.0
        for i in range(1, len(xs)):
            total += (xs[i] - xs[i - 1]) * (ys[i] + ys[i - 1]) / 2.0
        return total

    def _sync_x_spinboxes(self):
        self.window_left_x_sb.blockSignals(True)
        self.window_right_x_sb.blockSignals(True)
        if self._selected_window_idx is not None and 0 <= self._selected_window_idx < len(self._windows):
            x0, x1 = self._windows[self._selected_window_idx]["x"]
            self.window_left_x_sb.setValue(x0)
            self.window_right_x_sb.setValue(x1)
        self.window_left_x_sb.blockSignals(False)
        self.window_right_x_sb.blockSignals(False)

    def _on_window_x_edited(self, idx):
        if self._selected_window_idx is None or not (0 <= self._selected_window_idx < len(self._windows)):
            return
        sb = self.window_left_x_sb if idx == 0 else self.window_right_x_sb
        typed = sb.value()
        xs = self._get_current_plot_xvalues()
        # snap to whichever real data point is closest to what was typed -
        # there's no such thing as a window edge that isn't at a real point
        nearest = min(xs, key=lambda v: abs(v - typed)) if xs else typed
        self._windows[self._selected_window_idx]["x"][idx] = nearest
        self._redraw_all_windows()
        self._sync_x_spinboxes()

    # --- dragging a window's edges directly on the plot ------------------
    def _on_canvas_press(self, event):
        if self.prtls_plot_toolbar.mode.name != "NONE":
            return  # Pan or Zoom is active - let matplotlib's own drag handling own the click, not window-edge-grabbing
        if self.active_tool is None or not self._windows:
            return
        if event.inaxes != self.prtls_plot_canvas.axes or event.xdata is None:
            return
        xlim = self.prtls_plot_canvas.axes.get_xlim()
        grab_tol = (xlim[1] - xlim[0]) * 0.02
        # closest edge across every window, so overlapping/nearby windows
        # still resolve to whichever one is genuinely nearest the click -
        # and on an exact tie (fully overlapping windows), <= rather than
        # < means the LATER window in the loop wins, i.e. the most
        # recently added one, matching how it's drawn on top visually
        # (see _redraw_all_windows, which draws them in list order)
        best, best_dist = None, None
        for wi, win in enumerate(self._windows):
            for ei, lx in enumerate(win["x"]):
                d = abs(event.xdata - lx)
                if d < grab_tol and (best_dist is None or d <= best_dist):
                    best, best_dist = (wi, ei), d
        if best is not None:
            self._dragging = best
            self._selected_window_idx = best[0]
            self._sync_x_spinboxes()

    def _on_canvas_motion(self, event):
        # cursor feedback: a horizontal double-arrow whenever the mouse is
        # on or close to a draggable window edge (even just hovering, not
        # only while actively dragging) - the plain pointer otherwise
        self._update_cursor_for_position(event)

        if self._dragging is None or event.xdata is None:
            return
        wi, ei = self._dragging
        new_x = event.xdata
        xs = self._get_current_plot_xvalues()
        if xs:
            # gently magnetic: snap to the nearest real data point only
            # when already close to it, not from anywhere on the plot
            xlim = self.prtls_plot_canvas.axes.get_xlim()
            snap_tol = (xlim[1] - xlim[0]) * 0.015
            nearest = min(xs, key=lambda v: abs(v - new_x))
            if abs(nearest - new_x) < snap_tol:
                new_x = nearest
        self._windows[wi]["x"][ei] = new_x
        self._redraw_all_windows()
        self._sync_x_spinboxes()

    def _is_near_window_edge(self, event):
        if self.active_tool is None or not self._windows:
            return False
        if event.inaxes != self.prtls_plot_canvas.axes or event.xdata is None:
            return False
        xlim = self.prtls_plot_canvas.axes.get_xlim()
        hover_tol = (xlim[1] - xlim[0]) * 0.02
        return any(abs(event.xdata - lx) < hover_tol for win in self._windows for lx in win["x"])

    def _update_cursor_for_position(self, event):
        # Pan/Zoom being active means matplotlib is managing its own cursor
        # for that mode (a hand/crosshair, the same as in Timelapse Imaging)
        # - overriding it here on every motion event was clobbering that,
        # which is why Pan/Zoom never visibly changed the cursor on this tab
        if self.prtls_plot_toolbar.mode.name != "NONE":
            return
        if self._dragging is not None or self._is_near_window_edge(event):
            self.prtls_plot_canvas.setCursor(Qt.SizeHorCursor)
        else:
            self.prtls_plot_canvas.setCursor(Qt.ArrowCursor)

    def _on_canvas_release(self, event):
        self._dragging = None

    # ------------------------------------------------------------------
    # Add to O2 Activity Data
    # ------------------------------------------------------------------
    def _on_add_to_postprocessed_clicked(self):
        if self.active_tool is None or self._selected_window_idx is None or not (0 <= self._selected_window_idx < len(self._windows)):
            self._show_message("No analysis window active",
                                "Select Finite Difference, Slope, Integral, or Mean first.")
            return
        # the window as REAL times (what the saved t1/t2 mean), whichever
        # way the x-axis is currently displayed
        window_x = [self._x_to_time(x) for x in self._windows[self._selected_window_idx]["x"]]
        results, results_std = self._compute_tool_results_for_selected_window()
        if not results:
            self._show_message("Nothing to add",
                                "The current window doesn't contain at least 2 data points for any ROI.")
            return

        dialog = QDialog(self.widget)
        dialog.setWindowTitle("Add to O2 Activity Data")
        v = QVBoxLayout(dialog)
        error_note = QLabel(f"Error estimate: {self._last_std_method}")
        error_note.setToolTip(
            "block bootstrap: the ROI's blocks of pixels are resampled and the calculation repeated, so structure "
            "that is the same at every time point cancels (needs lifetime_o2_blocks.csv, written by Timelapse Imaging).\n"
            "pixel spread: the cautious fallback worked out from the ROI's per-point spread alone.")
        v.addWidget(error_note)
        v.addWidget(QLabel("Title for this data:"))
        row = QHBoxLayout()
        name_edit = QLineEdit()
        row.addWidget(name_edit, stretch=1)
        save_btn = QPushButton("Save")
        row.addWidget(save_btn)
        v.addLayout(row)

        def on_save():
            name = name_edit.text().strip()
            if not name:
                return
            self._save_postprocessed(name, results, window_x, results_std)
            dialog.accept()

        save_btn.clicked.connect(on_save)
        name_edit.returnPressed.connect(on_save)
        dialog.exec()

    def _save_postprocessed(self, name, results, window_x, results_std=None):
        # what the numbers were computed from: the measurement actually on
        # the plot (the first one, if several are layered) - NOT whatever the
        # dropdown happens to have selected, which moves on to the next
        # dataset after every plot and can be changed at any time
        measurement_name = self._plotted_measurements[0] if self._plotted_measurements else self.measurement_data_cb.currentText()
        measurement_kind = self.loaded_data.get(measurement_name, {}).get("value_kind")
        entry = {
            "name": name,
            "tool": self.active_tool,
            "measurement": measurement_name,
            "value_kind": measurement_kind,   # kept with the entry, so its y-label doesn't depend on that data still being loaded
            "po2_unit": self.po2_unit,
            "window_x": list(window_x),
            "t_unit": self.prtls_plot_canvas.time_unit,
            "results": dict(results),
            "results_std": dict(results_std or {}),  # same shape as results - what the O2 Activity Plot's error bars show
            "std_method": self._last_std_method,  # how those stds were obtained: "block bootstrap" or "pixel spread" - written into the saved file's header
        }
        self.postprocessed_cache.append(entry)
        # deliberately no longer writes anything to disk here - that only
        # happens when "Save O2 Activity Data" is clicked (see
        # _on_save_postprocessed_clicked), which can write every cached
        # entry (not just this one) in a single, explicit action

    # ------------------------------------------------------------------
    # Save O2 Activity Data - writes to disk only when this button is
    # clicked (never automatically), governed by the two checkboxes below it
    # ------------------------------------------------------------------
    def _on_save_postprocessed_clicked(self):
        save_plotted = self.save_plotted_postprocessed_ckb.isChecked()
        save_all = self.save_all_postprocessed_ckb.isChecked()
        if not save_plotted and not save_all:
            self._show_message("Nothing to save", "Check at least one of the two options below this button first.")
            return
        if save_plotted and not self.post_plot_canvas.series:
            self._show_message("Nothing plotted", "Plot something in the O2 Activity Plot first, or uncheck "
                                                    "'Save Plotted O2 Activity Data'.")
            return
        if save_all and not self.postprocessed_cache:
            self._show_message("No O2 Activity Data cached", "Use 'Add to O2 Activity Data' first, or "
                                                                  "uncheck 'Save All O2 Activity Data'.")
            return

        folder = QFileDialog.getExistingDirectory(self.widget, "Choose a folder to save O2 Activity Data into")
        if not folder:
            return

        written = []
        try:
            if save_plotted:
                written += self._save_plotted_postprocessed(folder)
            if save_all:
                written += self._save_all_postprocessed(folder)
        except Exception as e:
            self._show_message("Could not save", str(e), icon=QMessageBox.Warning)
            return

        self._show_message("Saved", f"Wrote {len(written)} file(s) to:\n{folder}")

    @staticmethod
    def _std_cell(value):
        """A standard deviation as a CSV cell: blank where there is none
        (missing, or NaN) so Excel shows an empty cell rather than 'nan',
        full precision otherwise."""
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return ""
        return f"{value:.10g}"

    def _save_plotted_postprocessed(self, folder):
        """One (x, y, std) CSV per ROI line currently shown in the O2
        Activity Plot - column headers are exactly the plot's own axis
        labels (the std column's is the y label + " std", in the same unit)
        - plus one image of the plot itself. The std column is always
        written, whether or not the plot is currently drawing its error
        bars - that's a display choice, the std is data. Tab-delimited, not
        comma - a comma-delimited file opens as a single column in Excel
        under some regional settings (where Excel expects semicolons and
        treats comma as the decimal separator instead) - tab is read
        correctly regardless of locale."""
        ax = self.post_plot_canvas.axes
        xlabel = ax.get_xlabel() or "x"
        ylabel = ax.get_ylabel() or "y"
        written = []
        for roi_id, data in self.post_plot_canvas.series.items():
            safe_roi = "".join(c if c.isalnum() or c in "-_ " else "_" for c in str(roi_id)).strip() or "ROI"
            path = os.path.join(folder, f"o2_activity_plot_ROI{safe_roi}.csv")
            stds = data.get("std") or [None] * len(data["t"])
            with open(path, "w", newline="") as f:
                w = csv.writer(f, delimiter="\t")
                w.writerow([xlabel, ylabel, f"{ylabel} std"])
                for x, y, sd in zip(data["t"], data["y"], stds):
                    w.writerow([x, y, self._std_cell(sd)])
            written.append(path)
        image_path = os.path.join(folder, "o2_activity_plot.png")
        self.post_plot_canvas.fig.savefig(image_path)
        written.append(image_path)
        return written

    def _save_all_postprocessed(self, folder):
        """One CSV per entry ever added via 'Add to O2 Activity Data'
        this session - which tool it is (mean/finite_difference/etc) goes
        in the filename, not as a column in the file itself. Column
        headers are t1/t2 (the window's own bounds) and whatever the
        computed value actually is - the same label the O2 Activity Plot
        itself would show for this entry as dataset 1 (see
        _compute_postprocessed_ylabel), not a generic "value" - followed by
        that label + " std": the value's standard deviation (see
        _compute_tool_results for how it's obtained). Tab-delimited - see
        _save_plotted_postprocessed's own comment on why."""
        written = []
        for entry in self.postprocessed_cache:
            safe_name = "".join(c if c.isalnum() or c in "-_ " else "_" for c in entry["name"]).strip() or "postprocessed"
            tool = entry.get("tool") or "unknown"
            path = os.path.join(folder, f"postprocessed_{safe_name}_{tool}.csv")
            x0, x1 = entry["window_x"]
            value_label = self._compute_postprocessed_ylabel(entry)
            # finite difference has one value per data point, so each row
            # also needs that point's own time ("t"); the other tools have
            # one value per ROI for the whole window and no such column
            per_point = tool == "finite_difference"
            with open(path, "w", newline="") as f:
                w = csv.writer(f, delimiter="\t")
                method = entry.get("std_method") or "pixel spread"
                w.writerow(["roi_id"] + (["t"] if per_point else []) + ["t1", "t2", value_label, f"{value_label} std ({method})"])
                for roi_id, value in entry["results"].items():
                    points = self._result_points(value)
                    stds = self._result_stds(entry, roi_id, len(points))
                    for (t, v), sd in zip(points, stds):
                        w.writerow([roi_id] + ([f"{t:g}"] if per_point else []) + [f"{x0:g}", f"{x1:g}", f"{v:g}", self._std_cell(sd)])
            written.append(path)
        return written

    # ------------------------------------------------------------------
    # Plot O2 Activity Data - builds an ordered sequence of previously
    # saved "Add to O2 Activity Data" entries, then plots them (one
    # point per dataset, in the chosen order, one line per ROI) in the
    # O2 Activity Plot window. Once something's been plotted this way,
    # the button becomes "Edit O2 Activity Data Plot" and reopens the
    # same dialog pre-populated with what's currently plotted, in order,
    # rather than starting from a single blank row.
    # ------------------------------------------------------------------
    _TOOL_DISPLAY_NAMES = {
        "mean": "Mean O2 Concentration",
        "finite_difference": "Finite Difference O2 Activity Rate",
        "slope": "O2 Activity Rate",
        "integral": "Cumulative O2 Exposure",
    }

    def _on_plot_postprocessed_clicked(self):
        if not self.postprocessed_cache:
            self._show_message(
                "No O2 Activity Data yet",
                "Use 'Add to O2 Activity Data' above (after selecting a "
                "Finite Difference/Slope/Integral/Mean window) at least once first.",
            )
            return

        dialog = QDialog(self.widget)
        dialog.setWindowTitle("Edit O2 Activity Data Plot" if self._postprocessed_plot_order else "Plot O2 Activity Data")
        dialog.setMinimumWidth(360)
        v = QVBoxLayout(dialog)

        list_widget = QListWidget()
        list_widget.setSelectionMode(QAbstractItemView.NoSelection)
        list_widget.setStyleSheet("QListWidget::item { border: none; }")
        v.addWidget(list_widget)

        # The list of chosen names (no trailing blank slot stored here -
        # rebuild() always adds exactly one blank row after these, to
        # pick a further dataset from) is the one and only source of
        # truth for order. Every add/reorder/selection-change mutates
        # THIS plain list, then fully rebuilds the QListWidget from it -
        # rather than trying to move/reuse existing QListWidgetItems and
        # their setItemWidget associations in place, which repeatedly
        # proved unreliable in practice (both with drag-and-drop and with
        # the up/down buttons that replaced it - takeItem/insertItem can
        # silently orphan a widget association on a row that was never
        # even touched by that particular move). A full rebuild is a few
        # more widget constructions per click, not something a user would
        # ever notice, and is trivially correct by construction instead.
        row_names = list(self._postprocessed_plot_order) if self._postprocessed_plot_order else []

        def required_tool():
            # once the first dataset is chosen, every further one has to
            # be the SAME tool - mixing e.g. a Mean with a Slope on one
            # axis wouldn't be a meaningful plot
            if not row_names:
                return None
            first_entry = next((e for e in self.postprocessed_cache if e["name"] == row_names[0]), None)
            return first_entry.get("tool") if first_entry else None

        def move_up(idx):
            if idx <= 0 or idx >= len(row_names):
                return
            row_names[idx - 1], row_names[idx] = row_names[idx], row_names[idx - 1]
            rebuild()

        def move_down(idx):
            if idx < 0 or idx >= len(row_names) - 1:
                return
            row_names[idx + 1], row_names[idx] = row_names[idx], row_names[idx + 1]
            rebuild()

        def on_combo_changed(idx, combo):
            name = combo.currentData()
            if idx < len(row_names):
                if not name:
                    del row_names[idx]
                    rebuild()
                else:
                    row_names[idx] = name
                    rebuild()  # a rebuild is needed now too - this can be the FIRST selection, which changes every other row/the blank row's own enabled set
            elif name:
                # the trailing blank row just got an actual selection
                row_names.append(name)
                rebuild()

        def rebuild():
            allowed_tool = required_tool()
            list_widget.clear()
            for i, name in enumerate(row_names + [""]):  # + one trailing blank row to add further datasets from
                item = QListWidgetItem()
                row_widget = QWidget()
                row_layout = QHBoxLayout(row_widget)
                row_layout.setContentsMargins(4, 2, 4, 2)

                # Plain ASCII carets, not the unicode triangle glyphs
                # (U+25B2/U+25BC) those replaced - those rendered as just
                # a vertical line/empty box on at least one real system
                # (a missing-glyph fallback), while a caret is guaranteed
                # to render everywhere.
                up_btn = QPushButton("^")
                up_btn.setFixedWidth(28)
                up_btn.setToolTip("Move this dataset up")
                up_btn.setEnabled(i < len(row_names) and i > 0)
                up_btn.clicked.connect(lambda _c=False, ii=i: move_up(ii))
                row_layout.addWidget(up_btn)
                down_btn = QPushButton("v")
                down_btn.setFixedWidth(28)
                down_btn.setToolTip("Move this dataset down")
                down_btn.setEnabled(i < len(row_names) - 1)
                down_btn.clicked.connect(lambda _c=False, ii=i: move_down(ii))
                row_layout.addWidget(down_btn)

                label = QLabel(f"Dataset {i + 1}:")
                row_layout.addWidget(label)
                combo = QComboBox()
                combo.addItem("", "")  # blank/placeholder - nothing chosen yet for this slot
                model = combo.model()
                for entry in self.postprocessed_cache:
                    tool_label = self._TOOL_DISPLAY_NAMES.get(entry["tool"], entry["tool"])
                    combo.addItem(f"{entry['name']} ({tool_label})", entry["name"])
                    if allowed_tool is not None and entry["tool"] != allowed_tool:
                        combo_item = model.item(combo.count() - 1)
                        combo_item.setFlags(combo_item.flags() & ~Qt.ItemIsEnabled)
                        # same explicit-grey treatment as the measurement
                        # dropdown's own disabled entries - consistently
                        # dark regardless of hover state, not just on it
                        combo_item.setForeground(QColor(140, 140, 140))
                if name:
                    found = combo.findData(name)
                    if found >= 0:
                        combo.setCurrentIndex(found)
                combo.currentIndexChanged.connect(lambda _idx, ii=i, c=combo: on_combo_changed(ii, c))
                row_layout.addWidget(combo, stretch=1)

                item.setSizeHint(row_widget.sizeHint())
                list_widget.addItem(item)
                list_widget.setItemWidget(item, row_widget)

        rebuild()

        plot_btn = QPushButton("Plot")

        def on_plot():
            if not row_names:
                self._show_message("Nothing selected", "Choose at least one dataset first.")
                return
            self._plot_postprocessed(list(row_names))
            dialog.accept()

        plot_btn.clicked.connect(on_plot)
        v.addWidget(plot_btn)
        dialog.exec()

    def _compute_postprocessed_ylabel(self, first_entry):
        """An 'appropriate' y-label for the O2 Activity Plot, based on
        dataset 1's own tool and the quantity it was computed from (O2 or
        lifetime, with O2's own real unit) - e.g. 'Mean Lifetime (\u00b5s)' for
        a Mean of lifetime data, 'Finite Difference O2 (% Air Sat)' for a
        Finite Difference of O2 data. Falls back to the plain default,
        'Value (-)', if the source measurement's own kind isn't available
        for some reason (e.g. it's since been removed from
        self.loaded_data). Not interactively editable - see
        _open_plot_settings for the x-label, which is."""
        value_kind = first_entry.get("value_kind") or self.loaded_data.get(first_entry.get("measurement"), {}).get("value_kind")
        if value_kind == "pO2":
            base = f"O2 ({first_entry.get('po2_unit') or self.po2_unit})"
        elif value_kind == "lifetime":
            base = "Lifetime (\u00b5s)"
        else:
            return "Value (-)"
        tool = first_entry.get("tool")
        t_unit = first_entry.get("t_unit") or "s"
        tool_label = {"mean": "Mean", "finite_difference": "Finite Difference",
                      "slope": "Slope", "integral": "Integral"}.get(tool)
        if tool_label is None:
            return "Value (-)"
        if tool == "mean":
            return f"{tool_label} {base}"
        # finite difference/slope/integral: splice the extra rate/time unit
        # into the SAME parens as base's own unit, e.g. "Slope Lifetime
        # (\u00b5s/s)" - finite difference is a rate too (per point, see
        # _compute_tool_values_for_range), so it gets the same "/time"
        base_value, base_unit = base[:-1].split(" (", 1)
        if tool in ("slope", "finite_difference"):
            return f"{tool_label} {base_value} ({base_unit}/{t_unit})"
        return f"{tool_label} {base_value} ({base_unit}\u00b7{t_unit})"

    def _popout_plot(self, source_canvas, title):
        """Open a standalone, larger window mirroring source_canvas: it
        gets every add_point/reset the original does (live updates) and has
        its own independent zoom/pan/home state, until closed. Same
        mechanism as PRTLController._popout_plot in prtl.py (Timelapse
        Imaging's own plots) - duplicated rather than shared since that
        one lives on a different controller class, but behaves identically.
        Like that one, this doesn't mirror this controller's own extra
        overlay artists (the draggable analysis windows on
        prtls_plot_canvas) - only what TimeSeriesCanvas.series itself
        holds."""
        dialog = QDialog(self.widget)
        dialog.setWindowTitle(title)
        dialog.resize(760, 520)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(8, 16, 8, 8)  # a bit more room above the toolbar than right at the very top edge

        mirror_canvas = TimeSeriesCanvas(source_canvas.title, source_canvas.ylabel, show_title=source_canvas.show_title,
                                          xlabel_override=source_canvas.xlabel_override)
        mirror_canvas.time_unit = source_canvas.time_unit
        mirror_canvas.show_std = source_canvas.show_std
        if getattr(source_canvas, "integer_x_ticks", False):
            mirror_canvas.integer_x_ticks = True  # whole-number x ticks (measurement # axis) - style_axes() applies this on every rebuild
            mirror_canvas.axes.xaxis.set_major_locator(MaxNLocator(integer=True))
        mirror_canvas.series = {
            roi_id: {"t": list(data["t"]), "y": list(data["y"]), "std": list(data.get("std", [])), "index": data["index"]}
            for roi_id, data in source_canvas.series.items()
        }
        mirror_canvas._redraw(source_canvas.time_unit)
        if source_canvas._user_view_locked:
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

    def _open_plot_settings(self, canvas, allow_xlabel_edit, allow_x_mode=False):
        """The 'Settings' button beside either plot's toolbar - lets the
        user set explicit x/y axis limits and turn the plot's error bars
        (standard deviation) on or off - off by default on both plots here.
        On the Mean Lifetime/O2 Plot (allow_x_mode) it also switches the
        x-axis between time and measurement number, like the same option in
        Timelapse Imaging's plot settings; on the O2 Activity Plot only
        (allow_xlabel_edit), its x-axis label too - that used to be
        editable by hovering/clicking the x-label directly, moved here
        instead per explicit request."""
        dialog = QDialog(self.widget)
        dialog.setWindowTitle("Plot settings")
        layout = QVBoxLayout(dialog)

        form = QFormLayout()
        cur_xlim = canvas.axes.get_xlim()
        cur_ylim = canvas.axes.get_ylim()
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

        xlabel_edit = None
        if allow_xlabel_edit:
            layout.addWidget(QLabel("X-axis label:"))
            xlabel_edit = QLineEdit(canvas.axes.get_xlabel())
            layout.addWidget(xlabel_edit)

        x_mode_ckb = None
        if allow_x_mode:
            x_mode_ckb = QCheckBox("Use measurement # instead of time for the x-axis")
            x_mode_ckb.setChecked(self._x_mode == "measurement")
            x_mode_ckb.setToolTip("Only changes how the plot is drawn - rates and integrals are still calculated over real time.")
            layout.addWidget(x_mode_ckb)

        std_ckb = QCheckBox("Show error bars (std)")
        std_ckb.setChecked(canvas.show_std)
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
                if new_mode != self._x_mode:
                    self._set_x_mode(new_mode)
                    mode_changed = True
            show = std_ckb.isChecked()
            for c in [canvas] + list(canvas._mirrors):  # an open "Expand" window follows too
                c.set_show_std(show)
            if mode_changed:
                # the x limit fields above were filled in from the PREVIOUS
                # x-axis (time or measurement number, whichever this isn't) -
                # applying them now would clip the plot to a range that
                # made sense before the switch but not after it, so fitting
                # the rebuilt data always wins here, as in Timelapse Imaging
                canvas.unlock_and_autoscale()
            else:
                canvas.axes.set_xlim(spins["xmin"].value(), spins["xmax"].value())
                canvas.axes.set_ylim(spins["ymin"].value(), spins["ymax"].value())
                canvas._user_view_locked = True  # an explicit limit set here should survive new data arriving too, same as a manual zoom/pan does
            if xlabel_edit is not None:
                new_label = xlabel_edit.text().strip()
                if new_label:
                    canvas.xlabel_override = new_label
                    # set directly on the axes (and draw() directly, not
                    # redraw_now()) - the normal add-point redraw path can
                    # take a "fast path" that skips reapplying axis labels
                    # when it assumes they haven't changed (see
                    # TimeSeriesCanvas._redraw's own comments)
                    canvas.axes.set_xlabel(new_label)
            canvas._apply_tight_layout()
            canvas.draw()
            if canvas is self.prtls_plot_canvas:
                self._redraw_all_windows()  # turning error bars on/off can rebuild the axes, which takes the analysis windows with it
            dialog.accept()

        apply_btn.clicked.connect(on_apply)
        cancel_btn.clicked.connect(dialog.reject)
        dialog.exec()

    def _plot_postprocessed(self, names):
        """Plots the given O2 Activity dataset names, in the order
        given, in the O2 Activity Plot window - x is just the running
        position of each plotted value (1, 2, 3, ...) in the sequence the
        user built up (windows in the chosen order, and within a window
        each ROI's values one after the other - see the layout loop
        below), not any property of the data itself, since these can be
        totally unrelated windows from different measurements; the point
        is showing them side by side. One line per ROI (the
        union of every ROI id that appears in any of the selected
        entries) - an entry that doesn't have a particular ROI (e.g. it
        was computed from a measurement where that ROI didn't exist)
        just leaves a gap in that ROI's line at that position rather than
        erroring out."""
        entries = []
        for name in names:
            entry = next((e for e in self.postprocessed_cache if e["name"] == name), None)
            if entry is not None:
                entries.append(entry)
        if not entries:
            return
        self.post_plot_canvas.xlabel_override = "Value (-)"
        self.post_plot_canvas.ylabel = self._compute_postprocessed_ylabel(entries[0])
        self.post_plot_canvas.reset("index")
        roi_ids = []
        for entry in entries:
            for roi_id in entry["results"]:
                if roi_id not in roi_ids:
                    roi_ids.append(roi_id)
        # x positions are handed out one per plotted value, in order: for
        # each window (dataset) in turn, each ROI's values one after the
        # other (a ROI's block is contiguous, so its own points read
        # left-to-right as a trace), then on to the next window starting
        # right after - spacing 1 throughout. A Mean/Slope/Integral
        # contributes 1 value per ROI, a Finite Difference one per data
        # point in its window. Each ROI is still one series, so its points
        # are joined by a line, across windows too.
        next_x = 1
        for entry in entries:
            for i, roi_id in enumerate(roi_ids):
                if roi_id not in entry["results"]:
                    continue
                points = self._result_points(entry["results"][roi_id])
                stds = self._result_stds(entry, roi_id, len(points))
                for (_, y), sd in zip(points, stds):
                    self.post_plot_canvas.add_point(roi_id, i, next_x, y, "index", std_value=sd, redraw=False)
                    next_x += 1
        self.post_plot_canvas.redraw_now()

        self._postprocessed_plot_order = [e["name"] for e in entries]
        self.plot_postprocessed_btn.setText("Edit O2 Activity Data Plot")
