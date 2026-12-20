#!/usr/bin/env python3
"""ERPA Viewer. Shows one trial's full-height path, with head-direction points and lines.

Run: python -m erpa.extras.viewer [session-file]
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

from erpa import __version__

# Left controls panel width (pixels). Adjust these values to tune the sidebar
# width across Mac laptops, Mac desktops, and Linux Mint (Cinnamon) displays.
LEFT_PANEL_MIN_WIDTH = 312      # Minimum sidebar width (px; increased 20% from 260)
LEFT_PANEL_MAX_WIDTH = 516      # Maximum sidebar width (px; increased 20% from 430)
LEFT_PANEL_DEFAULT_WIDTH = 312  # Initial sidebar width (px; increased 20% from 260)

# Measure categories collapsed by default on launch.
DEFAULT_COLLAPSED_GROUPS = frozenset({"Centroid", "Accumulation and reversals"})


def create_viewer_class():
    """Return the ERPA Viewer window class, loading the Qt libraries only when needed.

    The Viewer shows one trial at a time. A full-height path with head
    direction marks sits beside panels of frame-by-frame signals. Loading
    Qt on demand keeps the rest of ERPA usable without a desktop. It also
    allows the Viewer to be tested without a screen. Needs the optional
    ``PySide6`` package, installed with the ``viewer`` extra.

    Returns
    -------
    type
        A Qt main-window class. Create one with ``Viewer()``, then call its
        ``open_path`` method with any file of a saved session.

    Examples
    --------
    Opening the window needs a desktop session, so this example is shown
    but not run in automatic checks. ::

        from PySide6 import QtWidgets
        from erpa.extras.viewer.erpa_viewer import create_viewer_class

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        Viewer = create_viewer_class()
        window = Viewer()
        window.open_path("processed/R01_s1_ERPA.joblib")
        window.show()
        app.exec()
    """
    os.environ["QT_API"] = "pyside6"
    from PySide6 import QtCore, QtGui, QtWidgets
    import matplotlib

    matplotlib.use("QtAgg")
    from matplotlib.backends.backend_qtagg import (
        FigureCanvasQTAgg,
        NavigationToolbar2QT,
    )
    from matplotlib.figure import Figure
    import numpy as np
    import pandas as pd
    from .viewer_core import (
        resolve_session,
        discover_sessions,
        load_viewer_session,
        available_measures,
        default_measures,
        measure_info,
        build_figure,
        phenotype_column,
        has_trial_type_column,
        sortable_scalar_columns,
        filter_trial_keys,
        DEFAULT_HEADING_EVERY,
        MEASURE_PRESETS,
    )

    class ViewerComboBox(QtWidgets.QComboBox):
        """Keep the arrow visible in narrow panels and across platform themes."""

        def __init__(self, parent=None):
            super().__init__(parent)
            # Use Qt's built-in arrow rendering without external image assets.
            # Keep the style alive: QWidget.setStyle does not take ownership.
            self._combo_style = QtWidgets.QStyleFactory.create("Fusion")
            if self._combo_style is not None:
                self._combo_style.setParent(self)
                self.setStyle(self._combo_style)
            self.setSizeAdjustPolicy(
                QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            self.setMinimumContentsLength(10)
            self.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Expanding,
                QtWidgets.QSizePolicy.Policy.Fixed,
            )

    class PlotCanvas(FigureCanvasQTAgg):
        """Allow shrinking to the viewport instead of insisting on figure inches."""

        def minimumSizeHint(self):
            return QtCore.QSize(0, 0)

    class Loader(QtCore.QObject):
        """File I/O only. Matplotlib/Qt drawing stays on the main thread."""

        finished = QtCore.Signal(object)
        failed = QtCore.Signal(str)
        done = QtCore.Signal()

        def __init__(self, files, representation):
            super().__init__()
            self.files, self.representation = files, representation

        @QtCore.Slot()
        def run(self):
            try:
                self.finished.emit(load_viewer_session(self.files, self.representation))
            except Exception:
                self.failed.emit(traceback.format_exc())
            finally:
                self.done.emit()

    class Viewer(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle(f"ERPA Viewer {__version__}")
            self.data = None
            self.sessions = []
            self.canvas = None
            self.navbar = None
            self.thread = None
            self.worker = None
            self.loading = False
            self.loading_files = None
            self.focus_mode = False
            self.splitter_sizes = None
            self.overlay_messages = []
            self.pending_key = None
            self.pending_measures = []
            self.cursor_pinned = False
            self.cursor_lines = []
            self.cursor_point = None
            self.cursor_stick = None
            self.cursor_cids = []
            self.sort_descending = False
            self.settings = QtCore.QSettings("ERPA", "ERPA Viewer")
            saved_measures = self.settings.value("measures", None)
            if saved_measures:
                try:
                    parsed = json.loads(str(saved_measures))
                    if isinstance(parsed, list):
                        self.pending_measures = [str(m) for m in parsed]
                except (ValueError, TypeError):
                    pass
            self.render_timer = QtCore.QTimer(self)
            self.render_timer.setSingleShot(True)
            self.render_timer.setInterval(150)
            self.render_timer.timeout.connect(self.redraw)
            self.setAcceptDrops(True)
            self._make_widgets()
            self._make_menus()
            self.replace_canvas(Figure(figsize=(11.2, 5.5)))
            self._fit_initial_window()
            self._restore_preferences()
            self.statusBar().showMessage(
                "Open an ERPA session file. F: focus plots; Alt+Left/Right: change trial."
            )
            # A bare F must not interrupt typing in search/trial/spin-box fields.
            QtWidgets.QApplication.instance().installEventFilter(self)

        def _fit_initial_window(self):
            screen = self.screen() or QtWidgets.QApplication.primaryScreen()
            if screen is None:
                self.resize(1200, 760)
                return
            area = screen.availableGeometry()
            width = min(1450, max(1, int(area.width() * 0.94)))
            height = min(900, max(1, int(area.height() * 0.90)))
            self.resize(width, height)
            self.move(
                area.x() + (area.width() - width) // 2,
                area.y() + (area.height() - height) // 2,
            )

        def _make_widgets(self):
            root = QtWidgets.QWidget()
            self.setCentralWidget(root)
            outer = QtWidgets.QVBoxLayout(root)
            outer.setContentsMargins(6, 6, 6, 4)
            outer.setSpacing(4)
            self.top_widget = QtWidgets.QWidget()
            top = QtWidgets.QHBoxLayout(self.top_widget)
            top.setContentsMargins(0, 0, 0, 0)
            self.open_button = QtWidgets.QPushButton("Open session…")
            self.open_button.clicked.connect(self.open_dialog)
            top.addWidget(self.open_button)
            self.session_box = ViewerComboBox()
            self.session_box.setMinimumContentsLength(10)
            self.session_box.setSizeAdjustPolicy(
                QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            self.session_box.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Expanding,
                QtWidgets.QSizePolicy.Policy.Fixed,
            )
            self.session_box.setToolTip("Session")
            self.session_box.currentIndexChanged.connect(self.select_session)
            top.addWidget(self.session_box, 1)
            self.save_button = QtWidgets.QPushButton("Save figure…")
            self.save_button.setToolTip("Save current viewing figure as SVG (Inkscape) or 300 DPI PNG.")
            self.save_button.clicked.connect(self.save_figure)
            self.save_button.setEnabled(False)
            top.addWidget(self.save_button)
            self.focus_button = QtWidgets.QPushButton("Focus plots")
            self.focus_button.setToolTip(
                "Hide controls and toolbar (F); Escape restores controls."
            )
            self.focus_button.clicked.connect(
                lambda: self.focus_action.setChecked(True)
            )
            top.addWidget(self.focus_button)
            outer.addWidget(self.top_widget)
            self.notice = QtWidgets.QLabel()
            self.notice.setWordWrap(True)
            self.notice.hide()  # No permanent explanatory banner.
            outer.addWidget(self.notice)
            self.splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
            self.splitter.setChildrenCollapsible(False)
            self.splitter.setHandleWidth(5)
            outer.addWidget(self.splitter, 1)

            # Scroll only the controls when laptop height is limited.
            self.controls = QtWidgets.QScrollArea()
            self.controls.setWidgetResizable(True)
            self.controls.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
            self.controls.setMinimumWidth(LEFT_PANEL_MIN_WIDTH)
            self.controls.setMaximumWidth(LEFT_PANEL_MAX_WIDTH)
            body = QtWidgets.QWidget()
            left = QtWidgets.QVBoxLayout(body)
            left.setContentsMargins(0, 0, 4, 0)
            left.setSpacing(4)
            left.setSizeConstraint(
                QtWidgets.QLayout.SizeConstraint.SetDefaultConstraint
            )
            row = QtWidgets.QHBoxLayout()
            self.previous_button = QtWidgets.QPushButton("◀ Previous")
            self.next_button = QtWidgets.QPushButton("Next ▶")
            self.previous_button.clicked.connect(lambda: self.step_trial(-1))
            self.next_button.clicked.connect(lambda: self.step_trial(1))
            row.addWidget(self.previous_button)
            row.addWidget(self.next_button)
            left.addLayout(row)
            filter_row = QtWidgets.QHBoxLayout()
            filter_row.setSpacing(4)
            self.outcome_filter = ViewerComboBox()
            for label, code in (
                ("All trials", "all"),
                ("Correct", "correct"),
                ("Error", "error"),
            ):
                self.outcome_filter.addItem(label, code)
            self.outcome_filter.setToolTip(
                "Filter displayed trials by outcome (and Single/Dual when trial_type is present)."
            )
            self.outcome_filter.currentIndexChanged.connect(self.refresh_trial_list)
            filter_row.addWidget(self.outcome_filter, 1)

            self.phenotype_filter = ViewerComboBox()
            self.phenotype_filter.addItem("All phenotypes", "all")
            self.phenotype_filter.setEnabled(False)
            self.phenotype_filter.setToolTip("Filter by phenotype when present in _Scalars.csv.")
            self.phenotype_filter.currentIndexChanged.connect(self.refresh_trial_list)
            filter_row.addWidget(self.phenotype_filter, 1)
            left.addLayout(filter_row)

            sort_row = QtWidgets.QHBoxLayout()
            sort_row.setSpacing(4)
            self.sort_box = ViewerComboBox()
            self.sort_box.addItem("Session order", None)
            self.sort_box.setToolTip("Sort trials by session order or a numeric scalar.")
            self.sort_box.currentIndexChanged.connect(self.refresh_trial_list)
            sort_row.addWidget(self.sort_box, 1)
            self.sort_dir_button = QtWidgets.QToolButton()
            self.sort_dir_button.setText("↑")
            self.sort_dir_button.setToolTip("Toggle ascending / descending scalar sort.")
            self.sort_dir_button.clicked.connect(self.toggle_sort_direction)
            sort_row.addWidget(self.sort_dir_button)
            left.addLayout(sort_row)

            self.trial_box = ViewerComboBox()
            self.trial_box.setEditable(True)
            self.trial_box.setSizeAdjustPolicy(
                QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            self.trial_box.setMinimumWidth(264)
            self.trial_box.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
            self.trial_box.completer().setFilterMode(QtCore.Qt.MatchFlag.MatchContains)
            self.trial_box.currentIndexChanged.connect(self.trial_changed)
            left.addWidget(self.trial_box)
            self.count_label = QtWidgets.QLabel("No session loaded")
            self.count_label.setWordWrap(True)
            left.addWidget(self.count_label)
            form = QtWidgets.QFormLayout()
            form.setContentsMargins(0, 0, 0, 0)
            form.setSpacing(4)
            form.setFieldGrowthPolicy(
                QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
            )
            form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
            self.time_box = ViewerComboBox()
            for title, key in (
                ("Saved origin", "saved"),
                ("Center entry", "center_entry"),
                ("Center exit", "center_exit"),
                ("Choice entry", "choice_entry"),
            ):
                self.time_box.addItem(title, key)
            self.time_box.currentIndexChanged.connect(self.queue_redraw)
            form.addRow("Time axis", self.time_box)
            self.trajectory_mode_label = QtWidgets.QLabel("Heading points + lines")
            self.trajectory_mode_label.setToolTip(
                "Saved-heading point/line display over the selected trajectory range. "
                "No event triangles or separate lower spatial panel."
            )
            form.addRow("Trajectory", self.trajectory_mode_label)
            self.trajectory_range_box = ViewerComboBox()
            self.trajectory_range_box.addItem("Default", "default")
            self.trajectory_range_box.addItem("Center → choice", "decision")
            self.trajectory_range_box.addItem("Full saved path", "full")
            self.trajectory_range_box.setSizeAdjustPolicy(
                QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            self.trajectory_range_box.setMinimumContentsLength(12)
            self.trajectory_range_box.setToolTip(
                "Default shows the trajectory for the time shown in the continuous plots. "
                "Center → choice shows center entry through choice entry. "
                "Full saved path shows all saved trajectory frames. "
                "Light Okabe-Ito blue marks frames before center entry and after choice entry."
            )
            self.trajectory_range_box.currentIndexChanged.connect(self._on_range_changed)
            form.addRow("Trajectory range", self.trajectory_range_box)
            self.crop_signals_box = QtWidgets.QCheckBox("Crop signals (center → choice)")
            self.crop_signals_box.setEnabled(False)
            self.crop_signals_box.setToolTip(
                "Zoom signal x-axes to center entry through choice entry (±0.05 s) and rescale y-axes."
            )
            self.crop_signals_box.toggled.connect(self.queue_redraw)
            form.addRow("", self.crop_signals_box)
            self.heading_every = QtWidgets.QSpinBox()
            self.heading_every.setRange(1, 100)
            self.heading_every.setValue(DEFAULT_HEADING_EVERY)
            self.heading_every.setSuffix(" frames")
            self.heading_every.setToolTip(
                "Spacing of heading point/line samples in the selected trajectory range."
            )
            self.heading_every.valueChanged.connect(self.queue_redraw)
            form.addRow("Heading every", self.heading_every)
            left.addLayout(form)
            left.addWidget(QtWidgets.QLabel("Measures"))
            preset_row = QtWidgets.QHBoxLayout()
            preset_row.setSpacing(4)
            self.preset_box = ViewerComboBox()
            self.preset_box.setToolTip("Apply a saved measure preset.")
            self.preset_box.currentIndexChanged.connect(self.apply_preset)
            preset_row.addWidget(self.preset_box, 1)
            self.save_preset_button = QtWidgets.QToolButton()
            self.save_preset_button.setText("Save…")
            self.save_preset_button.setToolTip("Save the currently checked measures as a custom preset.")
            self.save_preset_button.clicked.connect(self.save_custom_preset)
            preset_row.addWidget(self.save_preset_button)
            left.addLayout(preset_row)
            self.search_box = QtWidgets.QLineEdit()
            self.search_box.setPlaceholderText("Filter measures")
            self.search_box.textChanged.connect(self.filter_measures)
            left.addWidget(self.search_box)
            self.measure_tree = QtWidgets.QTreeWidget()
            self.measure_tree.setHeaderHidden(True)
            self.measure_tree.setMinimumHeight(100)
            self.measure_tree.itemChanged.connect(self.queue_redraw)
            self.measure_tree.currentItemChanged.connect(self.describe_measure)
            left.addWidget(self.measure_tree, 1)
            self.definition = QtWidgets.QLabel()
            self.definition.setWordWrap(True)
            self.definition.setMinimumHeight(0)
            self.definition.setTextInteractionFlags(
                QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
            )
            left.addWidget(self.definition)
            left.addWidget(QtWidgets.QLabel("Saved scalar values"))
            self.scalar_search = QtWidgets.QLineEdit()
            self.scalar_search.setPlaceholderText("Filter scalars (Ctrl+C copies rows)")
            self.scalar_search.textChanged.connect(self.filter_scalars)
            left.addWidget(self.scalar_search)
            self.scalar_table = QtWidgets.QTableWidget(0, 2)
            self.scalar_table.setMinimumHeight(90)
            self.scalar_table.setHorizontalHeaderLabels(["Measure", "Value"])
            self.scalar_table.setEditTriggers(
                QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
            )
            header = self.scalar_table.horizontalHeader()
            header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Interactive)
            header.setStretchLastSection(False)
            self.scalar_table.setColumnWidth(0, 120)  # Measure
            self.scalar_table.setColumnWidth(1, 150)  # Value
            self.scalar_table.setHorizontalScrollBarPolicy(
                QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded
            )
            self.scalar_table.setHorizontalScrollMode(
                QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel
            )
            self.scalar_table.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Ignored,
                QtWidgets.QSizePolicy.Policy.Expanding,
            )
            self.scalar_table.setWordWrap(True)
            self.scalar_table.setSelectionBehavior(
                QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
            )
            copy_scalars = QtGui.QAction("Copy", self.scalar_table)
            copy_scalars.setShortcut(QtGui.QKeySequence.StandardKey.Copy)
            copy_scalars.setShortcutContext(
                QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut
            )
            copy_scalars.triggered.connect(self.copy_selected_scalars)
            self.scalar_table.addAction(copy_scalars)
            left.addWidget(self.scalar_table, 2)
            self.controls.setWidget(body)
            self.splitter.addWidget(self.controls)

            plot_container = QtWidgets.QWidget()
            plot_container.setMinimumSize(0, 0)
            self.plot_layout = QtWidgets.QVBoxLayout(plot_container)
            self.plot_layout.setContentsMargins(0, 0, 0, 0)
            self.plot_layout.setSpacing(2)
            self.toolbar_slot = QtWidgets.QWidget()
            self.toolbar_layout = QtWidgets.QVBoxLayout(self.toolbar_slot)
            self.toolbar_layout.setContentsMargins(0, 0, 0, 0)
            self.plot_layout.addWidget(self.toolbar_slot)
            self.scroll = QtWidgets.QScrollArea()
            self.scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
            self.scroll.setWidgetResizable(True)
            self.scroll.setHorizontalScrollBarPolicy(
                QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
            )
            self.scroll.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.plot_layout.addWidget(self.scroll, 1)
            self.splitter.addWidget(plot_container)
            self.splitter.setStretchFactor(0, 0)
            self.splitter.setStretchFactor(1, 1)
            self.splitter.setSizes([LEFT_PANEL_DEFAULT_WIDTH, 1050])

            self.restore_button = QtWidgets.QToolButton()
            self.restore_button.setText("Restore controls (F)")
            self.restore_button.clicked.connect(
                lambda: self.focus_action.setChecked(False)
            )
            self.statusBar().addPermanentWidget(self.restore_button)
            self.restore_button.hide()
            self.statusBar().setSizeGripEnabled(False)

        def _make_menus(self):
            menu = self.menuBar().addMenu("File")
            action = menu.addAction("Open session…")
            action.setShortcut(QtGui.QKeySequence.StandardKey.Open)
            action.triggered.connect(self.open_dialog)
            self.save_action = menu.addAction("Save viewing figure (SVG / PNG)…")
            self.save_action.setShortcut(QtGui.QKeySequence.StandardKey.Save)
            self.save_action.triggered.connect(self.save_figure)
            self.svg_text = menu.addAction("Editable SVG text")
            self.svg_text.setCheckable(True)
            self.svg_text.setChecked(True)
            self.svg_text.setToolTip(
                "svg.fonttype='none'; unchecked converts text to paths."
            )
            menu.addSeparator()
            menu.addAction("Quit", self.close)
            view = self.menuBar().addMenu("View")
            self.focus_action = view.addAction("Focus plots")
            self.focus_action.setCheckable(True)
            self.focus_action.setShortcut(QtGui.QKeySequence("F"))
            self.focus_action.toggled.connect(self.set_focus_mode)
            self.fit_action = view.addAction("Fit plots to window")
            self.fit_action.setCheckable(True)
            self.fit_action.setChecked(True)
            self.fit_action.toggled.connect(self.update_canvas_size)
            self.toolbar_action = view.addAction("Show plot toolbar")
            self.toolbar_action.setCheckable(True)
            self.toolbar_action.setChecked(True)
            self.toolbar_action.toggled.connect(self.update_toolbar_visibility)
            self.compact_action = view.addAction("Compact signal titles")
            self.compact_action.setCheckable(True)
            self.compact_action.setChecked(True)
            self.compact_action.toggled.connect(self.queue_redraw)
            view.addSeparator()
            prev = view.addAction("Previous trial")
            prev.setShortcut(QtGui.QKeySequence("Alt+Left"))
            prev.triggered.connect(lambda: self.step_trial(-1))
            following = view.addAction("Next trial")
            following.setShortcut(QtGui.QKeySequence("Alt+Right"))
            following.triggered.connect(lambda: self.step_trial(1))
            self.escape_shortcut = QtGui.QShortcut(QtGui.QKeySequence("Escape"), self)
            self.escape_shortcut.activated.connect(self._on_escape)
            help_menu = self.menuBar().addMenu("Help")
            help_menu.addAction("About / interpretation", self.about)
            help_menu.addAction("Show loaded-file information", self.file_info)

        def eventFilter(self, obj, event):
            if (
                event.type() == QtCore.QEvent.Type.ShortcutOverride
                and event.key() == QtCore.Qt.Key.Key_F
            ):
                widget = QtWidgets.QApplication.focusWidget()
                if isinstance(
                    widget,
                    (
                        QtWidgets.QLineEdit,
                        QtWidgets.QAbstractSpinBox,
                        QtWidgets.QTextEdit,
                        QtWidgets.QPlainTextEdit,
                    ),
                ):
                    event.accept()
                    return True
                if isinstance(widget, QtWidgets.QComboBox) and widget.isEditable():
                    event.accept()
                    return True
            return super().eventFilter(obj, event)

        def set_focus_mode(self, enabled):
            enabled = bool(enabled)
            if self.focus_action.isChecked() != enabled:
                self.focus_action.setChecked(enabled)
                return
            if enabled and not self.focus_mode:
                self.splitter_sizes = self.splitter.sizes()
            self.focus_mode = enabled
            self.controls.setVisible(not enabled)
            self.top_widget.setVisible(not enabled)
            self.restore_button.setVisible(enabled)
            if not enabled and self.splitter_sizes:
                self.splitter.setSizes(self.splitter_sizes)
            self.refresh_notice()
            self.update_toolbar_visibility()
            self.update_canvas_size()
            if self.canvas is not None:
                self.canvas.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
                # No data redraw: keep the current zoom and axis limits.
                self.canvas.draw_idle()

        def update_toolbar_visibility(self, *unused):
            self.toolbar_slot.setVisible(
                not self.focus_mode and self.toolbar_action.isChecked()
            )

        def refresh_notice(self):
            notes = list(self.data.warnings) if self.data is not None else []
            notes.extend(self.overlay_messages)
            self.notice.setText(" | ".join(notes))
            self.notice.setVisible(bool(notes) and not self.focus_mode)

        def about(self):
            QtWidgets.QMessageBox.information(
                self,
                "ERPA Viewer",
                f"ERPA Viewer {__version__} (integrated)\n\n"
                "F: focus plots. Escape: restore controls. Alt+Left/Right: previous/next trial.\n\n"
                "The full-height spatial panel uses light Okabe-Ito blue before center entry "
                "and after choice entry, and dark blue between center entry and choice entry. "
                "Heading points/lines show saved head direction without arrowheads. Their "
                "geometry and adjustable frame spacing are unchanged.\n\n"
                "Trajectory range selects Default (matching the time shown in the continuous "
                "plots), Center → choice (center entry through choice entry), or Full saved "
                "path. Event triangles are not displayed.\n\n"
                "Ports are 2.54 cm diameter circles when a saved pixel_to_cm calibration is available; "
                "otherwise an uncalibrated-marker notice is shown.\n\n"
                "Signal categories, labels, and units come from the ERPA measure registry and saved movement-export metadata. "
                "Dashed event lines: center entry blue, center exit vermilion, choice entry green, and reward reddish purple (when retrieval is present). "
                "The event legend sits above the right-hand plots.\n\n"
                "Signals retain all saved rows from the Continuous file.",
            )

        def file_info(self):
            if self.data is None:
                return
            d = self.data
            text = "\n".join(
                str(d.files.path(k)) for k in ("joblib", "scalars", d.representation)
            )
            text += f"\n\nJoin key: {d.id_column}\nMatched trials: {len(d.keys)}"
            text += "\n\n" + "\n".join(list(d.warnings) + self.overlay_messages)
            if self.canvas is not None:
                figure_range = getattr(
                    self.canvas.figure, "erpa_viewer_trajectory_range", "default"
                )
                window = getattr(
                    self.canvas.figure, "erpa_viewer_trajectory_window", None
                )
                range_label = {
                    "default": "Default (continuous window)",
                    "decision": "Center entry to choice entry",
                    "full": "Full saved path",
                }.get(figure_range, str(figure_range))
                text += f"\nTrajectory range: {range_label}"
                if window is not None:
                    text += f" (local frames {window[0]}–{window[1]}, inclusive)"
                text += "\nSignal panels: full saved range"
                plots = getattr(self.canvas.figure, "erpa_entry_plots", [])
                for plot in plots:
                    for record in plot["events"]:
                        text += (
                            f"\n{record['event']}: local frame={record['frame']}, "
                            f"saved t={record['time_s']}, status={record['status']}"
                        )
            QtWidgets.QMessageBox.information(self, "Loaded files", text)

        def open_dialog(self):
            if self.loading:
                return
            start = str(self.settings.value("directory", str(Path.home())))
            name, _ = QtWidgets.QFileDialog.getOpenFileName(
                self,
                "Open ERPA session file",
                start,
                "ERPA files (*_ERPA.joblib *_Scalars.csv *_Continuous.parquet)",
            )
            if name:
                self.open_path(name)

        def open_path(self, path):
            if self.loading:
                return
            try:
                files = resolve_session(path)
                self.sessions = discover_sessions(files.directory)
                self.settings.setValue("directory", str(files.directory))
                self.session_box.blockSignals(True)
                self.session_box.clear()
                for f in self.sessions:
                    self.session_box.addItem(f.stem)
                self.session_box.setCurrentIndex(
                    [s.stem for s in self.sessions].index(files.stem)
                )
                self.session_box.blockSignals(False)
                self.start_load(files)
            except Exception:
                self.restore_selectors()
                self.show_error(traceback.format_exc())

        def select_session(self, index):
            if self.loading or index < 0 or index >= len(self.sessions):
                return
            try:
                files = self.sessions[index]
                self.start_load(files)
            except Exception:
                self.restore_selectors()
                self.show_error(traceback.format_exc())

        def start_load(self, files):
            if self.loading:
                return
            representation = "Continuous"
            if not files.path(representation).is_file():
                raise FileNotFoundError(
                    f"The Viewer requires a Continuous file: {files.path(representation)}"
                )
            self.pending_key = self.trial_box.currentData()
            self.pending_measures = self.selected_measures()
            self.loading = True
            self.loading_files = files
            self.render_timer.stop()
            for widget in (
                self.open_button,
                self.session_box,
                self.trial_box,
                self.measure_tree,
                self.time_box,
                self.trajectory_range_box,
                self.previous_button,
                self.next_button,
                self.heading_every,
                self.outcome_filter,
                self.phenotype_filter,
                self.sort_box,
                self.sort_dir_button,
                self.preset_box,
                self.save_preset_button,
                self.crop_signals_box,
            ):
                widget.setEnabled(False)
            self.save_button.setEnabled(False)
            self.statusBar().showMessage(f"Loading {files.stem}: {representation}")
            self.thread = QtCore.QThread(self)
            self.worker = Loader(files, representation)
            self.worker.moveToThread(self.thread)
            self.thread.started.connect(self.worker.run)
            self.worker.finished.connect(self.loaded)
            self.worker.failed.connect(self.load_failed)
            self.worker.done.connect(self.thread.quit)
            self.worker.done.connect(self.worker.deleteLater)
            self.thread.finished.connect(self.load_finished)
            self.thread.finished.connect(self.thread.deleteLater)
            self.thread.start()

        def restore_selectors(self):
            if self.data is None:
                return
            self.session_box.blockSignals(True)
            # A failed browse may have populated the dropdown from another folder.
            self.sessions = discover_sessions(self.data.files.directory)
            self.session_box.clear()
            for session in self.sessions:
                self.session_box.addItem(session.stem)
            index = self.session_box.findText(self.data.files.stem)
            if index >= 0:
                self.session_box.setCurrentIndex(index)
            self.session_box.blockSignals(False)

        @QtCore.Slot(object)
        def loaded(self, data):
            # Replace the currently displayed session.
            self.data = data
            prev_outcome = self.outcome_filter.currentData() or "all"
            self.outcome_filter.blockSignals(True)
            self.outcome_filter.clear()
            for label, code in (
                ("All trials", "all"),
                ("Correct", "correct"),
                ("Error", "error"),
            ):
                self.outcome_filter.addItem(label, code)
            if has_trial_type_column(data):
                self.outcome_filter.addItem("Single", "single")
                self.outcome_filter.addItem("Dual", "dual")
            o_idx = self.outcome_filter.findData(prev_outcome)
            self.outcome_filter.setCurrentIndex(o_idx if o_idx >= 0 else 0)
            self.outcome_filter.blockSignals(False)
            self.phenotype_filter.blockSignals(True)
            self.phenotype_filter.clear()
            self.phenotype_filter.addItem("All phenotypes", "all")
            pcol = phenotype_column(data)
            if pcol is not None:
                labels = sorted(
                    {str(v) for v in data.scalars[pcol].dropna().unique()}, key=str
                )
                for lbl in labels:
                    self.phenotype_filter.addItem(lbl, lbl)
            self.phenotype_filter.setEnabled(self.phenotype_filter.count() > 1)
            self.phenotype_filter.blockSignals(False)

            self.sort_box.blockSignals(True)
            self.sort_box.clear()
            self.sort_box.addItem("Session order", None)
            for col in sortable_scalar_columns(data):
                self.sort_box.addItem(f"Sort: {col}", col)
            self.sort_box.blockSignals(False)

            self.refresh_trial_list(redraw=False)
            self.populate_measures()
            self.populate_presets()
            self.overlay_messages = []
            self.refresh_notice()
            self.update_scalars()

        @QtCore.Slot(str)
        def load_failed(self, details):
            self.restore_selectors()
            self.show_error(details)

        @QtCore.Slot()
        def load_finished(self):
            self.loading = False
            self.worker = None
            self.thread = None
            for widget in (
                self.open_button,
                self.session_box,
                self.trial_box,
                self.measure_tree,
                self.time_box,
                self.trajectory_range_box,
                self.previous_button,
                self.next_button,
                self.heading_every,
                self.outcome_filter,
                self.sort_box,
                self.sort_dir_button,
                self.preset_box,
                self.save_preset_button,
            ):
                widget.setEnabled(True)
            self.phenotype_filter.setEnabled(self.phenotype_filter.count() > 1)
            self.crop_signals_box.setEnabled(self.data is not None)
            self.render_timer.stop()
            self.redraw()

        def populate_measures(self):
            self.measure_tree.blockSignals(True)
            self.measure_tree.clear()
            columns = available_measures(self.data)
            preferred = [m for m in self.pending_measures if m in columns]
            if not preferred:
                preferred = default_measures(self.data)
            groups = {}
            for name in columns:
                info = measure_info(
                    name, self.data.representation, self.data.signals.attrs
                )
                family = info["family"]
                if family not in groups:
                    parent = QtWidgets.QTreeWidgetItem([family])
                    self.measure_tree.addTopLevelItem(parent)
                    groups[family] = parent
                item = QtWidgets.QTreeWidgetItem([info["label"] + "  [" + name + "]"])
                item.setData(0, QtCore.Qt.ItemDataRole.UserRole, name)
                item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(
                    0,
                    (
                        QtCore.Qt.CheckState.Checked
                        if name in preferred
                        else QtCore.Qt.CheckState.Unchecked
                    ),
                )
                item.setToolTip(
                    0, f"{name}\n{info['description']}\nUnits: {info['unit']}"
                )
                groups[family].addChild(item)
            for family, parent in groups.items():
                parent.setExpanded(family not in DEFAULT_COLLAPSED_GROUPS)
            self.measure_tree.blockSignals(False)
            self.filter_measures(self.search_box.text())

        def selected_measures(self):
            if not hasattr(self, "measure_tree"):
                return []
            chosen = []
            for i in range(self.measure_tree.topLevelItemCount()):
                parent = self.measure_tree.topLevelItem(i)
                for j in range(parent.childCount()):
                    item = parent.child(j)
                    if item.checkState(0) == QtCore.Qt.CheckState.Checked:
                        chosen.append(item.data(0, QtCore.Qt.ItemDataRole.UserRole))
            return chosen

        def filter_measures(self, text):
            text = text.casefold()
            for i in range(self.measure_tree.topLevelItemCount()):
                parent = self.measure_tree.topLevelItem(i)
                visible = 0
                for j in range(parent.childCount()):
                    item = parent.child(j)
                    match = text in (item.text(0) + item.toolTip(0)).casefold()
                    item.setHidden(not match)
                    visible += match
                parent.setHidden(visible == 0)
                if text and visible > 0:
                    parent.setExpanded(True)

        def describe_measure(self, current, previous=None):
            if current is not None and current.parent() is not None:
                self.definition.setText(current.toolTip(0))

        def _restore_preferences(self):
            geom = self.settings.value("geometry", None)
            if geom is not None:
                self.restoreGeometry(geom)
            saved_align = self.settings.value("time_align", None)
            if saved_align is not None:
                idx = self.time_box.findData(saved_align)
                if idx >= 0:
                    self.time_box.setCurrentIndex(idx)
            saved_range = self.settings.value("trajectory_range_v2", None)
            if saved_range is not None:
                idx = self.trajectory_range_box.findData(saved_range)
                if idx >= 0:
                    self.trajectory_range_box.setCurrentIndex(idx)
            saved_crop = self.settings.value("crop_signals", False)
            self.crop_signals_box.setChecked(str(saved_crop).lower() in ("true", "1"))
            self.crop_signals_box.setEnabled(self.data is not None)
            saved_every = self.settings.value("heading_every", None)
            if saved_every is not None:
                try:
                    self.heading_every.setValue(int(saved_every))
                except (TypeError, ValueError):
                    pass

        def _save_preferences(self):
            self.settings.setValue("geometry", self.saveGeometry())
            self.settings.setValue("time_align", self.time_box.currentData())
            self.settings.setValue(
                "trajectory_range_v2", self.trajectory_range_box.currentData()
            )
            self.settings.setValue("crop_signals", self.crop_signals_box.isChecked())
            self.settings.setValue("heading_every", self.heading_every.value())
            chosen = self.selected_measures()
            if chosen:
                self.settings.setValue("measures", json.dumps(chosen))

        def _on_escape(self):
            if self.focus_mode:
                self.focus_action.setChecked(False)
            elif self.cursor_pinned:
                self.cursor_pinned = False
                self._hide_cursor()

        def _on_range_changed(self, *_):
            self.queue_redraw()

        def _custom_presets(self) -> dict[str, list[str]]:
            raw = self.settings.value("custom_presets", None)
            if not raw:
                return {}
            try:
                parsed = json.loads(str(raw))
                if isinstance(parsed, dict):
                    return {
                        str(k): [str(m) for m in v]
                        for k, v in parsed.items()
                        if isinstance(v, list)
                    }
            except (ValueError, TypeError):
                pass
            return {}

        def populate_presets(self):
            self.preset_box.blockSignals(True)
            self.preset_box.clear()
            self.preset_box.addItem("Preset…", None)
            avail = set(available_measures(self.data)) if self.data is not None else set()
            for name, cols in MEASURE_PRESETS.items():
                matched = [c for c in cols if c in avail]
                if matched:
                    self.preset_box.addItem(f"{name} ({len(matched)})", matched)
            for name, cols in self._custom_presets().items():
                matched = [c for c in cols if c in avail]
                if matched:
                    self.preset_box.addItem(f"★ {name} ({len(matched)})", matched)
            self.preset_box.setCurrentIndex(0)
            self.preset_box.blockSignals(False)

        def apply_preset(self, index):
            cols = self.preset_box.itemData(index)
            if not cols or self.data is None:
                return
            wanted = set(cols)
            self.measure_tree.blockSignals(True)
            for i in range(self.measure_tree.topLevelItemCount()):
                parent = self.measure_tree.topLevelItem(i)
                for j in range(parent.childCount()):
                    item = parent.child(j)
                    name = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
                    item.setCheckState(
                        0,
                        (
                            QtCore.Qt.CheckState.Checked
                            if name in wanted
                            else QtCore.Qt.CheckState.Unchecked
                        ),
                    )
            self.measure_tree.blockSignals(False)
            self.queue_redraw()

        def save_custom_preset(self):
            chosen = self.selected_measures()
            if not chosen:
                return
            name, ok = QtWidgets.QInputDialog.getText(
                self, "Save measure preset", "Preset name:"
            )
            name = name.strip()
            if not ok or not name:
                return
            presets = self._custom_presets()
            presets[name] = chosen
            self.settings.setValue("custom_presets", json.dumps(presets))
            self.populate_presets()
            self.statusBar().showMessage(f"Saved preset '{name}' ({len(chosen)} measures).")

        def toggle_sort_direction(self):
            self.sort_descending = not self.sort_descending
            self.sort_dir_button.setText("↓" if self.sort_descending else "↑")
            self.refresh_trial_list()

        def refresh_trial_list(self, *unused, redraw: bool = True):
            if self.data is None:
                return
            current_key = self.trial_box.currentData() or self.pending_key
            keys = filter_trial_keys(
                self.data,
                outcome=self.outcome_filter.currentData() or "all",
                phenotype=self.phenotype_filter.currentData() or "all",
                sort_by=self.sort_box.currentData(),
                descending=self.sort_descending,
            )
            pcol = phenotype_column(self.data)
            self.trial_box.blockSignals(True)
            self.trial_box.clear()
            for key in keys:
                t = self.data.trials_by_key[key]
                s = self.data.scalar_by_key.loc[key]
                extra = ""
                if pcol is not None and pd.notna(s.get(pcol)):
                    extra = f", {s[pcol]}"
                desc = (
                    f"{self.data.id_column}={key}  |  "
                    f"type={t.get('trial_type', '?')}, err={t.get('error', '?')}{extra}"
                )
                self.trial_box.addItem(desc, key)
            if current_key in keys:
                self.trial_box.setCurrentIndex(keys.index(current_key))
            elif keys:
                self.trial_box.setCurrentIndex(0)
            self.trial_box.blockSignals(False)
            self.count_label.setText(
                f"{len(keys)}/{len(self.data.keys)} trials shown | join: {self.data.id_column}"
            )
            if redraw and not self.loading:
                self.update_scalars()
                self.queue_redraw()

        def filter_scalars(self, text):
            needle = text.casefold().strip()
            for row in range(self.scalar_table.rowCount()):
                k_item = self.scalar_table.item(row, 0)
                v_item = self.scalar_table.item(row, 1)
                hay = ((k_item.text() if k_item else "") + " " + (v_item.text() if v_item else "")).casefold()
                self.scalar_table.setRowHidden(row, bool(needle) and needle not in hay)

        def copy_selected_scalars(self):
            rows = sorted({idx.row() for idx in self.scalar_table.selectedIndexes()})
            if not rows:
                return
            lines = []
            for r in rows:
                if self.scalar_table.isRowHidden(r):
                    continue
                k = self.scalar_table.item(r, 0)
                v = self.scalar_table.item(r, 1)
                lines.append(f"{k.text() if k else ''}\t{v.text() if v else ''}")
            if lines:
                QtWidgets.QApplication.clipboard().setText("\n".join(lines))

        def _hide_cursor(self):
            changed = False
            for line in self.cursor_lines:
                if line.get_visible():
                    line.set_visible(False)
                    changed = True
            for artist in (self.cursor_point, self.cursor_stick):
                if artist is not None and artist.get_visible():
                    artist.set_visible(False)
                    changed = True
            if changed and self.canvas is not None:
                self.canvas.draw_idle()

        def _update_cursor_at(self, xdata: float):
            if self.canvas is None:
                return
            fig = self.canvas.figure
            cdata = getattr(fig, "erpa_viewer_cursor_data", None)
            if not cdata or not len(cdata["t"]):
                return
            t_arr = cdata["t"]
            idx = int(np.argmin(np.abs(t_arr - float(xdata))))
            t_val = float(t_arr[idx])
            frame = int(cdata["frames"][idx])

            for line in self.cursor_lines:
                line.set_xdata([t_val, t_val])
                line.set_visible(True)

            xy = cdata["xy"]
            tip_xy = cdata["tip_xy"]
            if 0 <= frame < len(xy) and np.isfinite(xy[frame]).all():
                if self.cursor_point is not None:
                    self.cursor_point.set_data([xy[frame, 0]], [xy[frame, 1]])
                    self.cursor_point.set_visible(True)
                if (
                    self.cursor_stick is not None
                    and tip_xy is not None
                    and np.isfinite(tip_xy[frame]).all()
                ):
                    self.cursor_stick.set_data(
                        [xy[frame, 0], tip_xy[frame, 0]],
                        [xy[frame, 1], tip_xy[frame, 1]],
                    )
                    self.cursor_stick.set_visible(True)
                elif self.cursor_stick is not None:
                    self.cursor_stick.set_visible(False)
            else:
                if self.cursor_point is not None:
                    self.cursor_point.set_visible(False)
                if self.cursor_stick is not None:
                    self.cursor_stick.set_visible(False)

            pin_tag = " [pinned — click or Esc to clear]" if self.cursor_pinned else ""
            self.statusBar().showMessage(f"Cursor: t = {t_val:.3f} s | frame = {frame}{pin_tag}")
            self.canvas.draw_idle()

        def _setup_linked_cursor(self, fig):
            self.cursor_pinned = False
            self.cursor_lines = []
            self.cursor_point = None
            self.cursor_stick = None
            signal_axes = getattr(fig, "erpa_viewer_signal_axes", ())
            spatial_axes = getattr(fig, "erpa_viewer_spatial_axes", ())
            if not signal_axes or not spatial_axes:
                return
            for ax in signal_axes:
                line = ax.axvline(
                    0.0,
                    color="#D55E00",
                    linestyle="-",
                    linewidth=1.0,
                    alpha=0.85,
                    zorder=10,
                    visible=False,
                )
                self.cursor_lines.append(line)
            sp_ax = spatial_axes[0]
            (self.cursor_stick,) = sp_ax.plot(
                [], [], color="#D55E00", linewidth=2.2, zorder=10, visible=False
            )
            (self.cursor_point,) = sp_ax.plot(
                [],
                [],
                marker="o",
                markersize=6.5,
                color="#D55E00",
                markeredgecolor="white",
                markeredgewidth=0.8,
                zorder=11,
                visible=False,
            )

            sig_set = set(signal_axes)

            def _on_move(event):
                if self.cursor_pinned:
                    return
                if event.inaxes in sig_set and event.xdata is not None:
                    self._update_cursor_at(event.xdata)

            def _on_leave(event):
                if not self.cursor_pinned and event.inaxes in sig_set:
                    self._hide_cursor()

            def _on_click(event):
                if event.button != 1 or event.inaxes not in sig_set or event.xdata is None:
                    return
                if self.navbar is not None and getattr(self.navbar, "mode", ""):
                    return
                if self.cursor_pinned:
                    self.cursor_pinned = False
                    self._hide_cursor()
                else:
                    self.cursor_pinned = True
                    self._update_cursor_at(event.xdata)

            self.cursor_cids = [
                self.canvas.mpl_connect("motion_notify_event", _on_move),
                self.canvas.mpl_connect("axes_leave_event", _on_leave),
                self.canvas.mpl_connect("button_press_event", _on_click),
            ]

        def trial_changed(self, index):
            if self.data is not None and index >= 0:
                self.update_scalars()
                self.queue_redraw()

        def update_scalars(self):
            key = self.trial_box.currentData()
            if self.data is None or key not in self.data.keys:
                return
            values = self.data.scalar_by_key.loc[key]
            self.scalar_table.setRowCount(len(values))
            for row, (name, value) in enumerate(values.items()):
                self.scalar_table.setItem(row, 0, QtWidgets.QTableWidgetItem(str(name)))
                self.scalar_table.setItem(
                    row, 1, QtWidgets.QTableWidgetItem(str(value))
                )
            self.filter_scalars(self.scalar_search.text())

        def step_trial(self, delta):
            if not self.loading:
                i = self.trial_box.currentIndex() + delta
                if 0 <= i < self.trial_box.count():
                    self.trial_box.setCurrentIndex(i)

        def queue_redraw(self, *unused):
            if not self.loading:
                self.render_timer.start()

        def update_canvas_size(self, *unused):
            if self.canvas is None:
                return
            fit = self.fit_action.isChecked()
            count = getattr(self.canvas.figure, "erpa_viewer_signal_count", 4)
            self.canvas.setMinimumSize(0, 0 if fit else max(430, 150 * count + 90))
            self.canvas.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Ignored,
                (
                    QtWidgets.QSizePolicy.Policy.Ignored
                    if fit
                    else QtWidgets.QSizePolicy.Policy.Expanding
                ),
            )
            self.scroll.horizontalScrollBar().setValue(0)
            if fit:
                self.scroll.verticalScrollBar().setValue(0)
            self.canvas.updateGeometry()
            self.canvas.draw_idle()

        def replace_canvas(self, fig):
            if self.navbar is not None:
                self.toolbar_layout.removeWidget(self.navbar)
                self.navbar.setParent(None)
                self.navbar.deleteLater()
            if self.canvas is not None:
                for cid in self.cursor_cids:
                    self.canvas.mpl_disconnect(cid)
            self.cursor_cids = []
            old = self.scroll.takeWidget()
            if old is not None:
                if hasattr(old, "figure") and old.figure is not None:
                    old.figure.clf()
                old.deleteLater()
            self.canvas = PlotCanvas(fig)
            self._setup_linked_cursor(fig)
            self.canvas.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
            self.canvas.setMinimumSize(0, 0)
            self.canvas.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Ignored,
                QtWidgets.QSizePolicy.Policy.Ignored,
            )
            self.scroll.setWidget(self.canvas)
            # Omit the toolbar's coordinate readout, which forces a wide bar.
            self.navbar = NavigationToolbar2QT(self.canvas, self, coordinates=False)
            self.navbar.setIconSize(QtCore.QSize(16, 16))
            self.navbar.setFixedHeight(28)
            self.navbar.setStyleSheet("""
                QToolBar { spacing: 1px; padding: 0px; margin: 0px; }
                QToolButton { padding: 1px; margin: 0px; }
            """)
            self.toolbar_layout.addWidget(self.navbar)
            self.update_toolbar_visibility()
            self.update_canvas_size()
            if self.focus_mode:
                self.canvas.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
            self.canvas.draw_idle()

        def redraw(self):
            if self.loading or self.data is None:
                return
            key = self.trial_box.currentData()
            chosen = self.selected_measures()
            if not chosen:
                self.save_button.setEnabled(False)
                self.statusBar().showMessage(
                    "Select measures to plot. Previous figure remains unchanged."
                )
                return
            if key not in self.data.keys:
                return
            try:
                fig = build_figure(
                    self.data,
                    key,
                    chosen,
                    self.time_box.currentData(),
                    heading_every=self.heading_every.value(),
                    compact_labels=self.compact_action.isChecked(),
                    trajectory_range=self.trajectory_range_box.currentData(),
                    crop_signals=self.crop_signals_box.isChecked(),
                )
                self.overlay_messages = list(getattr(fig, "erpa_viewer_messages", []))
                self.replace_canvas(fig)
                self.refresh_notice()
                self.save_button.setEnabled(True)
                message = (
                    f"{self.data.files.stem} | {self.data.representation} | "
                    f"{self.data.id_column}={key} | {len(chosen)} measures"
                )
                if self.overlay_messages:
                    message += " | " + self.overlay_messages[0]
                self.statusBar().showMessage(message)
            except Exception:
                self.save_button.setEnabled(False)
                self.show_error(traceback.format_exc())

        def save_figure(self):
            if self.render_timer.isActive():
                self.render_timer.stop()
                self.redraw()
            if self.data is None or not self.save_button.isEnabled() or self.loading:
                return
            if not self.cursor_pinned:
                self._hide_cursor()
            key = str(self.trial_box.currentData()).replace("/", "_").replace("\\", "_")
            # Name the figure actually rendered, not a control awaiting redraw.
            figure_range = getattr(
                self.canvas.figure, "erpa_viewer_trajectory_range", "default"
            )
            suffix = f"_heading_{figure_range}"
            default = str(
                self.data.files.directory
                / (
                    f"{self.data.files.stem}_{self.data.representation}_trial_{key}{suffix}.svg"
                )
            )
            path, selected_filter = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Save current viewing figure",
                default,
                "SVG (*.svg);;PNG 300 DPI (*.png)",
            )
            if not path:
                return
            lower = path.lower()
            if lower.endswith(".png") or (
                not lower.endswith(".svg") and "png" in selected_filter.lower()
            ):
                if not lower.endswith(".png"):
                    path += ".png"
                fmt = "png"
            else:
                if not lower.endswith(".svg"):
                    path += ".svg"
                fmt = "svg"
            try:
                fig = self.canvas.figure
                self.canvas.draw()
                # Freeze the fitted layout during export; preserve the viewing
                # positions/zoom and restore responsive layout afterward.
                engine = fig.get_layout_engine()
                try:
                    fig.set_layout_engine("none")
                    if fmt == "svg":
                        with matplotlib.rc_context(
                            {
                                "svg.fonttype": (
                                    "none" if self.svg_text.isChecked() else "path"
                                )
                            }
                        ):
                            fig.savefig(path, format="svg", bbox_inches="tight")
                    else:
                        fig.savefig(path, format="png", dpi=300, bbox_inches="tight")
                finally:
                    fig.set_layout_engine(engine)
                self.statusBar().showMessage("Saved " + path)
            except Exception:
                self.show_error(traceback.format_exc())

        save_svg = save_figure

        def show_error(self, details):
            box = QtWidgets.QMessageBox(self)
            box.setIcon(QtWidgets.QMessageBox.Icon.Critical)
            box.setWindowTitle("ERPA Viewer")
            lines = details.strip().splitlines()
            box.setText(lines[-1] if lines else "Unknown error")
            box.setDetailedText(details)
            box.exec()

        def dragEnterEvent(self, event):
            if event.mimeData().hasUrls() and not self.loading:
                event.acceptProposedAction()

        def dropEvent(self, event):
            urls = event.mimeData().urls()
            if urls and not self.loading:
                self.open_path(urls[0].toLocalFile())

        def closeEvent(self, event):
            if self.loading:
                QtWidgets.QMessageBox.information(
                    self,
                    "File load in progress",
                    "Close the viewer after the current file load finishes.",
                )
                event.ignore()
            else:
                self._save_preferences()
                event.accept()

    return Viewer


def main(argv=None):
    """Open the ERPA Viewer from the command line.

    This runs the ``erpa-viewer`` command. Pass any file of a saved session
    to open it. The function returns when the window closes.

    Parameters
    ----------
    argv : list of str or None, optional
        Command-line arguments, for example ``["R01_s1_ERPA.joblib"]``. None
        reads them from the command line.

    Returns
    -------
    int
        0 when the window closes normally. 1 when the Qt libraries are
        missing.

    Examples
    --------
    Opening the window needs a desktop session, so this example is shown
    but not run in automatic checks. It does the same as the shell command
    ``erpa-viewer processed/R01_s1_ERPA.joblib``. ::

        from erpa.extras.viewer.erpa_viewer import main
        main(["processed/R01_s1_ERPA.joblib"])
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", action="version", version=f"ERPA Viewer {__version__}"
    )
    parser.add_argument(
        "file", nargs="?", help="Any companion file in a saved ERPA session"
    )
    args = parser.parse_args(argv)
    try:
        Viewer = create_viewer_class()
        from PySide6 import QtCore, QtWidgets
    except ImportError as exc:
        print(
            f"Startup dependency missing: {exc}\n"
            "Install the local package with its [viewer] extra in your ERPA environment, then restart Python.",
            file=sys.stderr,
        )
        return 1
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["ERPA Viewer"])
    window = Viewer()
    window.show()
    if args.file:
        QtCore.QTimer.singleShot(0, lambda: window.open_path(args.file))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())