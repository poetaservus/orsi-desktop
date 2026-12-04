"""Native IRUI registry. Every widget consumes revalidated, inert presentation data."""
from __future__ import annotations

import logging
from difflib import SequenceMatcher
from html import escape
from time import perf_counter

from PySide6.QtCore import QAbstractAnimation, QAbstractTableModel, QEasingCurve, QEvent, QModelIndex, QPoint, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QApplication, QCheckBox, QFrame, QGraphicsOpacityEffect, QGridLayout, QHeaderView,
                               QLabel, QLayout, QPushButton, QSlider, QStyle, QStyleOptionButton, QTableView, QToolTip,
                               QVBoxLayout, QWidget)

from app.conversation.interactive import (
    Choice, Container, Divider, LineChart, Metric, Range, Table, Text, Toggle,
    csv_text, filtered_rows, format_value, metric_value, validate_document,
)
from app.ui.inputs import ScrollSafeComboBox
from app.ui.localization import ui_text
from app.ui.motion_runtime import MotionVariantAnimation, motion_policy
from app.ui.theme_runtime import apply_theme_style, apply_theme_tree, theme_color

log = logging.getLogger(__name__)


class _ResponseButton(QPushButton):
    def sizeHint(self):  # noqa: N802
        hint = super().sizeHint()
        captions = (ui_text("Copy CSV"), ui_text("Reset controls"))
        if self.text() not in captions:
            return hint
        option = QStyleOptionButton()
        self.initStyleOption(option)
        width = max(self.fontMetrics().horizontalAdvance(text) for text in captions)
        size = self.style().sizeFromContents(QStyle.ContentsType.CT_PushButton, option,
                                            QSize(width, self.fontMetrics().height()), self)
        return QSize(size.width(), max(size.height(), hint.height()))


def button(text):
    result = _ResponseButton(ui_text(text))
    apply_theme_style(result, "QPushButton { color: #dce2ee; background: #243247; border: 1px solid #40536d; border-radius: 6px; padding: 6px 10px; } QPushButton:hover { background: #2d4059; } QPushButton:focus { border: 2px solid #91bfe0; } QPushButton:checked { background: #3b5675; }")
    return result


def label(text, parent=None):
    result = QLabel(str(text), parent)
    result.setTextFormat(Qt.TextFormat.PlainText)
    result.setWordWrap(True)
    result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return result


class _Layout(QFrame):
    def __init__(self, node, children):
        super().__init__()
        self.children_widgets = children
        self.columns = (node.columns or 2) if node.kind == "grid" else len(children) if node.kind == "row" else 1
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(*( (14, 12, 14, 12) if node.kind == "card" else (0, 0, 0, 0)))
        self.grid.setSpacing(12)
        self._active_columns = 0
        if node.kind == "card":
            self.setObjectName("iruiCard")
            apply_theme_style(self, "QFrame#iruiCard { background: #243247; border: 1px solid #40536d; border-radius: 10px; }")
        self.set_available_width(640)

    def set_available_width(self, width):
        margins = self.grid.contentsMargins()
        available = max(1, width - margins.left() - margins.right())
        columns = max(1, min(self.columns, int((available + 12) / 232)))
        if columns != self._active_columns:
            while self.grid.count():
                self.grid.takeAt(0)
            for index, child in enumerate(self.children_widgets):
                self.grid.addWidget(child, index // columns, index % columns)
            for index in range(max(self.columns, self._active_columns)):
                self.grid.setColumnStretch(index, 1 if index < columns else 0)
            self._active_columns = columns
        child_width = max(1, (available - (columns - 1) * 12) // columns)
        for child in self.children_widgets:
            if hasattr(child, "set_available_width"):
                child.set_available_width(child_width)
        self.updateGeometry()


class DataModel(QAbstractTableModel):
    def __init__(self, columns, rows, parent=None):
        super().__init__(parent)
        self.columns, self.rows = columns, list(rows)
        self.sort_column, self.sort_order = -1, Qt.SortOrder.AscendingOrder

    def rowCount(self, parent=QModelIndex()):  # noqa: N802
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):  # noqa: N802
        return 0 if parent.isValid() else len(self.columns)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        column = self.columns[index.column()]
        value = self.rows[index.row()][column.key]
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.AccessibleTextRole, Qt.ItemDataRole.ToolTipRole):
            return "—" if value is None else str(value)
        if role == Qt.ItemDataRole.TextAlignmentRole and column.type == "number":
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole, Qt.ItemDataRole.AccessibleTextRole):
            return self.columns[section].label if orientation == Qt.Orientation.Horizontal else section + 1
        return None

    def _sorted(self, rows):
        if self.sort_column < 0:
            return list(rows)
        key = self.columns[self.sort_column].key
        present = [r for r in rows if r[key] is not None]
        missing = [r for r in rows if r[key] is None]
        present.sort(key=lambda r: r[key], reverse=self.sort_order == Qt.SortOrder.DescendingOrder)
        return present + missing

    def set_rows(self, rows):
        rows = self._sorted(rows)
        if rows == self.rows:
            return False
        # Retained rows keep their selection and scroll anchors while filtering.
        keys = lambda values: [tuple(sorted(row.items())) for row in values]
        changes = SequenceMatcher(a=keys(self.rows), b=keys(rows), autojunk=False)
        for operation, first, last, start, end in reversed(changes.get_opcodes()):
            if operation == "equal":
                continue
            if last > first:
                self.beginRemoveRows(QModelIndex(), first, last - 1)
                del self.rows[first:last]
                self.endRemoveRows()
            if end > start:
                self.beginInsertRows(QModelIndex(), first, first + end - start - 1)
                self.rows[first:first] = rows[start:end]
                self.endInsertRows()
        return True

    def sort(self, column, order=Qt.SortOrder.AscendingOrder):
        if not -1 <= column < len(self.columns):
            return
        self.sort_column, self.sort_order = column, order
        self.set_rows(self.rows)


class _TableView(QTableView):
    def keyPressEvent(self, event):  # noqa: N802
        if event.modifiers() & Qt.KeyboardModifier.AltModifier and event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            column = max(0, self.currentIndex().column())
            self.sortByColumn(column, Qt.SortOrder.AscendingOrder if event.key() == Qt.Key.Key_Up else Qt.SortOrder.DescendingOrder)
            event.accept()
        else:
            super().keyPressEvent(event)


class _ChoiceControl(ScrollSafeComboBox):
    def paintEvent(self, event):  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(theme_color(self, "#dce2ee", "text"), 1.6,
                            Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        center = QPointF(self.width() - 16, self.height() / 2)
        path = QPainterPath(center + QPointF(-4, -2))
        path.lineTo(center + QPointF(0, 2))
        path.lineTo(center + QPointF(4, -2))
        painter.drawPath(path)


class DataTable(QWidget):
    def __init__(self, columns, rows, caption=""):
        super().__init__()
        self._fitting = False
        self._interacting = False
        self._fit_timer = QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.timeout.connect(self._fit_table)
        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        layout.setContentsMargins(0, 0, 0, 0)
        if caption:
            layout.addWidget(label(caption))
        self.view = _TableView(self)
        self._filter_pending = False
        self._height_start = self._height_target = None
        self._filter_opacity = QGraphicsOpacityEffect(self.view)
        self._filter_opacity.setOpacity(1.0)
        self._filter_opacity.setEnabled(False)
        self.view.setGraphicsEffect(self._filter_opacity)
        self._filter_transition = MotionVariantAnimation(self)
        self._filter_transition.setDuration(140)
        self._filter_transition.setStartValue(0.0)
        self._filter_transition.setEndValue(1.0)
        self._filter_transition.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._filter_transition.valueChanged.connect(self._filter_frame)
        self._filter_transition.finished.connect(self._finish_filter_transition)
        self.model = DataModel(columns, rows, self.view)
        self.model.rowsInserted.connect(self._schedule_fit)
        self.model.rowsRemoved.connect(self._schedule_fit)
        self.view.setModel(self.model)
        self.view.setAccessibleName(caption or ui_text("Response data"))
        self.view.setAccessibleDescription(ui_text("Read-only data. Activate a column header to sort, or use Alt+Up and Alt+Down on the current column."))
        self.view.setEditTriggers(QTableView.EditTrigger.NoEditTriggers)
        self.view.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.view.setWordWrap(True)
        self.view.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.view.setVerticalScrollMode(QTableView.ScrollMode.ScrollPerPixel)
        self.view.setHorizontalScrollMode(QTableView.ScrollMode.ScrollPerPixel)
        self.view.verticalHeader().hide()
        self.view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.view.horizontalHeader().setStretchLastSection(True)
        self.view.horizontalHeader().setMinimumSectionSize(90)
        self.view.horizontalHeader().sectionResized.connect(self._schedule_fit)
        self.view.horizontalScrollBar().rangeChanged.connect(self._schedule_fit)
        self.view.viewport().installEventFilter(self)
        self.view.setSortingEnabled(True)
        self.view.sortByColumn(-1, Qt.SortOrder.AscendingOrder)
        self.view.setMinimumWidth(0)
        apply_theme_style(self.view, "QTableView { color: #dce2ee; background: #243247; gridline-color: #40536d; border: 1px solid #40536d; } QHeaderView::section { color: #dce2ee; background: #243247; padding: 7px; border: 1px solid #40536d; } QTableView::item:selected { background: #3b5675; color: #f4f6fb; }")
        layout.addWidget(self.view)
        self.empty = label(ui_text("No data"))
        layout.addWidget(self.empty)
        self.copy = button("Copy CSV")
        self.copy.setAccessibleName(ui_text("Copy visible data as CSV"))
        self.copy.clicked.connect(self.copy_csv)
        layout.addWidget(self.copy, alignment=Qt.AlignmentFlag.AlignLeft)
        self.set_rows(rows)
        self.view.resizeColumnsToContents()
        for column in range(len(columns)):
            self.view.setColumnWidth(column, min(260, max(100, self.view.columnWidth(column))))

    def set_rows(self, rows, *, animate=False):
        animate = animate and self.isVisible() and not self._interacting and motion_policy(self).duration(140)
        if not animate:
            self._finish_filter_transition()
        changed = self.model.set_rows(rows)
        if changed and animate:
            transitioning = self._filter_pending or self._filter_transition.state() == QAbstractAnimation.State.Running
            self._opacity_start = self._filter_opacity.opacity() if transitioning else .7
            self._filter_transition.stop()
            self._height_start = self.view.height() if self.view.isVisible() else self.empty.height()
            self._height_target = None
            self._filter_pending = True
            self._filter_opacity.setEnabled(True)
            self._filter_opacity.setOpacity(self._opacity_start)
        self._sync_visibility()
        if changed:
            self._schedule_fit()

    def _sync_visibility(self):
        transitioning = self._filter_pending or self._filter_transition.state() == QAbstractAnimation.State.Running
        self.empty.setVisible(not self.model.rows and not self._interacting and not transitioning)
        self.view.setVisible(bool(self.model.rows) or self._interacting or transitioning)

    def _filter_frame(self, progress):
        if self._height_target is not None:
            self._set_view_height(round(self._height_start + (self._height_target - self._height_start) * progress))
            self._filter_opacity.setOpacity(self._opacity_start + (1 - self._opacity_start) * progress)

    def _finish_filter_transition(self):
        self._filter_transition.stop()
        self._filter_pending = False
        if self._height_target is not None:
            self._set_view_height(self._height_target)
        self._height_target = None
        self._filter_opacity.setOpacity(1.0)
        self._filter_opacity.setEnabled(False)
        self._sync_visibility()

    def _set_view_height(self, height):
        self.view.setFixedHeight(height)
        self.layout().invalidate()
        self.layout().activate()
        self.updateGeometry()

    def set_interacting(self, interacting):
        self._finish_filter_transition()
        self._interacting = interacting
        self.empty.setVisible(not self.model.rows and not interacting)
        self.view.setVisible(bool(self.model.rows) or interacting)
        if not interacting:
            self._schedule_fit()

    def _schedule_fit(self, *args):
        if not self._fitting:
            self._fit_timer.start(0)

    def _fit_table(self):
        self._fitting = True
        try:
            self.view.ensurePolished()
            self.view.resizeRowsToContents()
            if self._interacting:
                return
            header = self.view.horizontalHeader()
            header_height = max(header.height(), header.sizeHint().height())
            scrollbar = self.view.horizontalScrollBar()
            scroll_height = scrollbar.sizeHint().height() if header.length() > self.view.viewport().width() else 0
            chrome = header_height + 2 * self.view.frameWidth() + scroll_height
            height = chrome + self.view.verticalHeader().length()
            if height > 320:
                visible_rows = 0
                for row in range(self.model.rowCount()):
                    row_height = self.view.rowHeight(row)
                    if chrome + visible_rows + row_height > 320:
                        break
                    visible_rows += row_height
                height = chrome + visible_rows if visible_rows else 320
            transitioning = self._filter_transition.state() == QAbstractAnimation.State.Running
            if self._filter_pending or transitioning:
                if not self.model.rows:
                    height = self.empty.sizeHint().height()
                if self.isVisible() and motion_policy(self).duration(140):
                    if self._filter_pending or height != self._height_target:
                        self._filter_transition.stop()
                        self._height_start = self.view.height()
                        self._height_target = height
                        self._filter_pending = False
                        self._filter_transition.start()
                    return
                self._height_target = height
                self._finish_filter_transition()
            else:
                self._set_view_height(height)
        finally:
            self._fitting = False

    def eventFilter(self, watched, event):  # noqa: N802
        if watched is self.view.viewport() and event.type() == QEvent.Type.Resize:
            self._schedule_fit()
        return super().eventFilter(watched, event)

    def changeEvent(self, event):  # noqa: N802
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._schedule_fit()

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        self._schedule_fit()

    def hideEvent(self, event):  # noqa: N802
        self._finish_filter_transition()
        self._fit_timer.stop()
        super().hideEvent(event)

    def copy_csv(self):
        QApplication.clipboard().setText(csv_text(self.model.columns, self.model.rows))


def _chart_tick_labels(low, high):
    """Compact display-only y ticks; add precision when a narrow range needs it."""
    ticks = [low + index / 4 * (high - low) for index in range(5)]
    magnitude = max(abs(low), abs(high))
    # Retain scientific notation for extremes outside the readable compact range.
    if magnitude >= 1e15:
        return tuple(f"{value:.3g}" for value in ticks)
    scale, suffix = 1, ""
    for threshold, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
        if magnitude >= threshold:
            scale, suffix = threshold, unit
            break
    for precision in range(1, 7):
        labels = []
        for value in ticks:
            text = f"{value / scale:.{precision}f}".rstrip("0").rstrip(".")
            labels.append("0" if text in {"0", "-0"} else text + suffix)
        if len(set(labels)) == len(ticks):
            return tuple(labels)
    return tuple(f"{value:.3g}" for value in ticks)


class LinePlot(QWidget):
    """Linear data mapping, explicit gaps and keyboard-accessible source values."""
    def __init__(self, node, columns, rows, summary):
        super().__init__()
        self.node, self.columns, self.rows, self.summary = node, columns, list(rows), summary
        self.current = 0
        self.setFixedHeight(280)
        self.setMinimumWidth(0)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName(node.title or ui_text("Line chart"))
        self.setAccessibleDescription(ui_text("Use Left and Right to inspect data points. The data table contains all exact values."))
        self._points = []
        self._hover_target = None
        self._transition_from = None
        self._fade_transition = False
        self._progress = 1.0
        self._transition = MotionVariantAnimation(self)
        self._transition.setDuration(140)
        self._transition.setStartValue(0.0)
        self._transition.setEndValue(1.0)
        self._transition.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._transition.valueChanged.connect(self._advance_transition)
        self._transition.finished.connect(self._finish_transition)
        self._describe()

    def set_rows(self, rows, *, animate=False):
        rows = list(rows)
        if rows == self.rows:
            return
        _, low, high, points = self._visual_geometry()
        previous = {id(row): tuple(series[index] for series in points)
                    for index, row in enumerate(self.rows)}
        had_rows = bool(self.rows)
        self._finish_transition()
        self._clear_hover()
        self.rows = rows
        self.current = min(self.current, max(0, len(self.rows) - 1))
        self._describe()
        if animate and (had_rows or rows) and self.isVisible() and motion_policy(self).duration(140):
            self._transition_from = (low, high, previous)
            # Unrelated subsets have no shared points to morph: fade exact new geometry.
            self._fade_transition = not any(id(row) in previous for row in rows)
            self._progress = 0.0
            self._transition.start()
        self.update()

    def _advance_transition(self, value):
        self._progress = float(value)
        self._clear_hover()
        self.update()

    def _finish_transition(self):
        self._transition.stop()
        self._transition_from = None
        self._fade_transition = False
        self._progress = 1.0
        self.update()

    def _visual_geometry(self):
        area, low, high, points = self.geometry_data()
        if self._transition_from is not None and not self._fade_transition:
            old_low, old_high, previous = self._transition_from
            progress = self._progress
            low = old_low + (low - old_low) * progress
            high = old_high + (high - old_high) * progress
            for series_index, series in enumerate(points):
                for index, point in enumerate(series):
                    old = previous.get(id(self.rows[index]))
                    origin = old[series_index] if old is not None else None
                    if origin is not None and point is not None:
                        series[index] = origin + (point - origin) * progress
        return area, low, high, points

    def _describe(self):
        if not self.rows:
            text = ui_text("No data")
        else:
            row = self.rows[self.current]
            text = str(row[self.node.x]) + ": " + "; ".join(
                (s.label or next(c.label for c in self.columns if c.key == s.column)) + " " +
                ("—" if row[s.column] is None else str(row[s.column])) for s in self.node.series)
        self.summary.setText(text)
        self.summary.setAccessibleName(text)

    def geometry_data(self):
        area = QRectF(76, 20, max(1, self.width() - 96), max(1, self.height() - 72))
        xs = [r[self.node.x] for r in self.rows] if self.node.axis == "number" else list(range(len(self.rows)))
        ys = [r[s.column] for r in self.rows for s in self.node.series if r[s.column] is not None]
        low, high = (min(ys), max(ys)) if ys else (0, 1)
        if low == high:
            padding = max(1, abs(low) * 0.05)
            low, high = low - padding, high + padding
        xmin, xmax = (xs[0], xs[-1]) if len(xs) > 1 else ((xs[0] - 1, xs[0] + 1) if xs else (0, 1))
        points = []
        for series in self.node.series:
            points.append([None if row[series.column] is None else QPointF(
                area.left() + (x - xmin) / (xmax - xmin) * area.width(),
                area.bottom() - (row[series.column] - low) / (high - low) * area.height())
                for row, x in zip(self.rows, xs)])
        return area, low, high, points

    def series_color(self, index):
        dark = ("#91bfe0", "#8fcaac", "#f2a5a5", "#dbc084", "#c2a6ed")
        light = ("#1d4ed8", "#166534", "#b91c1c", "#854d0e", "#6b21a8")
        defaults = light if theme_color(self, "#243247", "surface").lightnessF() > .5 else dark
        return theme_color(self, defaults[index], f"chart_series_{index + 1}")

    def paintEvent(self, event):  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        area, low, high, self._points = self._visual_geometry()
        if self._fade_transition:
            painter.setOpacity(.7 + .3 * self._progress)
        text = theme_color(self, "#dce2ee", "text")
        border = theme_color(self, "#40536d", "border")
        painter.setPen(QPen(border, 1))
        painter.drawLine(area.bottomLeft(), area.bottomRight())
        painter.drawLine(area.topLeft(), area.bottomLeft())
        for index, value in enumerate(_chart_tick_labels(low, high)):
            fraction = index / 4
            y = area.bottom() - area.height() * fraction
            painter.setPen(QPen(border, 1, Qt.PenStyle.DotLine))
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            painter.setPen(text)
            painter.drawText(QRectF(0, y - 10, 70, 20), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, value)
        if not self.rows:
            painter.setPen(text)
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, ui_text("No data"))
        styles = (Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine, Qt.PenStyle.DotLine,
                  Qt.PenStyle.DashDotLine, Qt.PenStyle.DashDotDotLine)
        painter.save()
        painter.setClipRect(area.adjusted(-5, -5, 5, 5))
        for index, points in enumerate(self._points):
            color = self.series_color(index)
            painter.setPen(QPen(color, 2, styles[index]))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            path, connected = QPainterPath(), False
            for point in points:
                if point is None:
                    connected = False
                elif connected:
                    path.lineTo(point)
                else:
                    path.moveTo(point)
                    connected = True
            painter.drawPath(path)
            painter.setBrush(color)
            for point_index, point in enumerate(points):
                if point is not None:
                    radius = 4 if point_index == self.current else 2.5
                    if index % 2:
                        painter.drawRect(QRectF(point.x()-radius, point.y()-radius, radius*2, radius*2))
                    else:
                        painter.drawEllipse(point, radius, radius)
        painter.restore()
        painter.setPen(text)
        if self.rows:
            # Source labels are elided visually; keyboard summary retains exact text.
            count = len(self.rows)
            for index in sorted({0, self.current, count - 1}):
                fraction = index / (count - 1) if count > 1 else 0.5
                if self.node.axis == "number" and count > 1:
                    fraction = (self.rows[index][self.node.x] - self.rows[0][self.node.x]) / (self.rows[-1][self.node.x] - self.rows[0][self.node.x])
                x = area.left() + fraction * area.width()
                for series in self._points:
                    if series[index] is not None:
                        x = series[index].x()
                        break
                text_label = self.fontMetrics().elidedText(str(self.rows[index][self.node.x]), Qt.TextElideMode.ElideRight, 100)
                painter.drawText(QRectF(x - 50, area.bottom() + 8, 100, 24), Qt.AlignmentFlag.AlignCenter, text_label)
        if self.hasFocus():
            painter.setPen(QPen(theme_color(self, "#91bfe0", "focus"), 2, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect().adjusted(2, 2, -3, -3))

    def keyPressEvent(self, event):  # noqa: N802
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Home, Qt.Key.Key_End) and self.rows:
            self._finish_transition()
            self._clear_hover()
            if event.key() == Qt.Key.Key_Home:
                self.current = 0
            elif event.key() == Qt.Key.Key_End:
                self.current = len(self.rows) - 1
            else:
                self.current = max(0, min(len(self.rows) - 1, self.current + (1 if event.key() == Qt.Key.Key_Right else -1)))
            self._describe()
            self.update()
            event.accept()
        else:
            super().keyPressEvent(event)

    def _clear_hover(self):
        if self._hover_target is not None:
            QToolTip.hideText()
            self._hover_target = None

    def _hover(self, position, *, reshow=False):
        area, _, _, series = self._visual_geometry()
        candidates = [((point.x() - position.x()) ** 2 + (point.y() - position.y()) ** 2,
                       index, series_index, point)
                      for series_index, points in enumerate(series)
                      for index, point in enumerate(points) if point is not None]
        if not area.adjusted(-8, -8, 8, 8).contains(position) or not candidates:
            self._clear_hover()
            return
        distance, index, series_index, point = min(candidates, key=lambda candidate: candidate[:3])
        if distance > 12 ** 2:
            self._clear_hover()
            return
        target = (index, series_index)
        if target != self._hover_target or reshow:
            self._hover_target = target
            self.current = index
            self._describe()
            self.update()
            anchor = self.mapToGlobal(point.toPoint() + QPoint(12, -12))
            QToolTip.showText(anchor, "<qt>" + escape(self.summary.text()) + "</qt>", self)

    def mouseMoveEvent(self, event):  # noqa: N802
        self._hover(event.position())

    def event(self, event):
        if event.type() == QEvent.Type.ToolTip:
            self._hover(QPointF(event.pos()), reshow=True)
            return True
        return super().event(event)

    def leaveEvent(self, event):  # noqa: N802
        self._clear_hover()
        super().leaveEvent(event)

    def wheelEvent(self, event):  # noqa: N802
        self._clear_hover()
        super().wheelEvent(event)

    def hideEvent(self, event):  # noqa: N802
        self._finish_transition()
        self._clear_hover()
        super().hideEvent(event)

    def resizeEvent(self, event):  # noqa: N802
        self._finish_transition()
        self._clear_hover()
        super().resizeEvent(event)


class InteractiveResponse(QWidget):
    def __init__(self, document, parent=None):
        started = perf_counter()
        super().__init__(parent)
        self.document = validate_document(document)
        self.state, self.controls, self.displays = {}, {}, []
        self._sliding = set()
        self._resetting = False
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._refresh_timer.setInterval(16)
        self._refresh_timer.timeout.connect(lambda: self.refresh(animate=True))
        self.widgets = {}
        self.setAccessibleName(self.document.title)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 6)
        title = label(self.document.title)
        font = title.font()
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)
        self.root = self._build(self.document.root)
        layout.addWidget(self.root)
        if self.controls:
            self.reset_button = button("Reset controls")
            self.reset_button.clicked.connect(self.reset)
            layout.addWidget(self.reset_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.refresh()
        log.info("Interactive renderer: widgets=%d render_ms=%.3f", len(self.widgets), (perf_counter() - started) * 1000)

    def dataset(self, identity):
        return next(d for d in self.document.datasets if d.id == identity)

    def _build(self, node):
        if isinstance(node, Container):
            widget = _Layout(node, [self._build(child) for child in node.children])
        elif isinstance(node, Text):
            widget = label(node.text)
            if node.tone == "muted":
                apply_theme_style(widget, "color: #b1b8c8;")
            if node.tone == "heading":
                font = widget.font()
                font.setBold(True)
                widget.setFont(font)
        elif isinstance(node, Divider):
            widget = QFrame()
            widget.setFrameShape(QFrame.Shape.HLine)
        elif isinstance(node, Metric):
            widget = QWidget()
            layout = QVBoxLayout(widget)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(label(node.label))
            value = label("")
            font = value.font()
            font.setPointSizeF(font.pointSizeF() * 1.5)
            font.setBold(True)
            value.setFont(font)
            apply_theme_style(value, "color: #dce2ee; font-size: 24px; font-weight: 600;")
            layout.addWidget(value)
            self.displays.append((node, value))
        elif isinstance(node, Table):
            dataset = self.dataset(node.dataset)
            widget = DataTable(dataset.columns, dataset.rows, node.caption)
            self.displays.append((node, widget))
        elif isinstance(node, LineChart):
            dataset = self.dataset(node.dataset)
            widget = QWidget()
            layout = QVBoxLayout(widget)
            layout.setContentsMargins(0, 0, 0, 0)
            if node.title:
                layout.addWidget(label(node.title))
            summary = label("")
            plot = LinePlot(node, dataset.columns, dataset.rows, summary)
            layout.addWidget(plot)
            patterns = (ui_text("solid / circle"), ui_text("dash / square"), ui_text("dot / circle"),
                        ui_text("dash-dot / square"), ui_text("dash-dot-dot / circle"))
            legend = "; ".join(f"{s.label or next(c.label for c in dataset.columns if c.key == s.column)} ({patterns[i]})" for i, s in enumerate(node.series))
            layout.addWidget(label(legend))
            layout.addWidget(summary)
            columns = tuple(next(c for c in dataset.columns if c.key == key) for key in (node.x, *(s.column for s in node.series)))
            table = DataTable(columns, dataset.rows, ui_text("Chart data"))
            table.hide()
            show = button("Show chart data")
            show.setCheckable(True)
            show.setAccessibleDescription(ui_text("Show the equivalent data table with exact values."))
            show.toggled.connect(table.setVisible)
            layout.addWidget(show, alignment=Qt.AlignmentFlag.AlignLeft)
            layout.addWidget(table)
            self.displays.extend(((node, plot), (node, table)))
        else:
            widget = self._control(node)
        if not isinstance(node, Container):
            widget.setObjectName("irui_" + node.id)
        self.widgets[node.id] = widget
        return widget

    def _control(self, node):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        self.state[node.id] = node.initial
        if isinstance(node, Choice):
            title = label(node.label)
            control = _ChoiceControl()
            apply_theme_style(control, "QComboBox { color: #dce2ee; background: #243247; border: 1px solid #40536d; border-radius: 5px; padding: 6px 28px 6px 8px; } QComboBox:focus { border-color: #91bfe0; } QComboBox::drop-down { width: 28px; border: none; background: transparent; } QComboBox::down-arrow { image: none; width: 0; height: 0; } QComboBox QAbstractItemView { color: #dce2ee; background: #243247; selection-background-color: #3b5675; }")
            control.addItem(ui_text("All"), None)
            for option in node.options:
                control.addItem(option.label, option.id)
            control.setCurrentIndex(max(0, control.findData(node.initial)))
            title.setBuddy(control)
            layout.addWidget(title)
            control.currentIndexChanged.connect(lambda _: self._change(node.id, control.currentData()))
        elif isinstance(node, Toggle):
            control = QCheckBox(node.label.replace("&", "&&"))
            apply_theme_style(control, "QCheckBox { color: #dce2ee; spacing: 8px; } QCheckBox:focus { border: 1px solid #91bfe0; }")
            control.setChecked(node.initial)
            control.toggled.connect(lambda checked: self._change(node.id, checked))
        else:
            title = label(node.label)
            control = QSlider(Qt.Orientation.Horizontal)
            apply_theme_style(control, "QSlider { border: none; outline: none; } QSlider::groove:horizontal { height: 4px; background: #40536d; } QSlider::handle:horizontal { background: #91bfe0; width: 14px; margin: -5px 0; border-radius: 6px; }")
            control.setRange(0, round((node.maximum - node.minimum) / node.step))
            control.setValue(round((node.initial - node.minimum) / node.step))
            control.setToolTip(str(node.initial))
            title.setBuddy(control)
            layout.addWidget(title)
            self.range_labels = getattr(self, "range_labels", {})
            self.range_labels[node.id] = title
            def change(step):
                value = node.minimum + step * node.step
                title.setText(node.label + ": " + str(value))
                control.setAccessibleDescription(str(value))
                control.setToolTip(str(value))
                self._change(node.id, value)
            control.valueChanged.connect(change)
            control.sliderPressed.connect(lambda: self._start_slider(node.id))
            control.sliderReleased.connect(lambda: self._end_slider(node.id))
            title.setText(node.label + ": " + str(node.initial))
        control.setAccessibleName(node.label)
        layout.addWidget(control)
        self.controls[node.id] = (node, control)
        return widget

    def _change(self, identity, value):
        self.state[identity] = value
        if self._resetting:
            return
        if identity in self._sliding:
            # Coalesce drag events to a frame without postponing every frame.
            if not self._refresh_timer.isActive():
                self._refresh_timer.start()
        else:
            self.refresh(animate=True)

    def _start_slider(self, identity):
        self._sliding.add(identity)
        for _, widget in self.displays:
            if isinstance(widget, DataTable):
                widget.set_interacting(True)

    def _end_slider(self, identity):
        self._sliding.discard(identity)
        if not self._sliding:
            self._refresh_timer.stop()
            self.refresh(animate=True)
            for _, widget in self.displays:
                if isinstance(widget, DataTable):
                    widget.set_interacting(False)

    def reset(self):
        self._refresh_timer.stop()
        self._sliding.clear()
        self._resetting = True
        try:
            for identity, (node, control) in self.controls.items():
                if isinstance(node, Choice):
                    control.setCurrentIndex(max(0, control.findData(node.initial)))
                elif isinstance(node, Toggle):
                    control.setChecked(node.initial)
                else:
                    control.setValue(round((node.initial - node.minimum) / node.step))
                self.state[identity] = node.initial
        finally:
            self._resetting = False
        for _, widget in self.displays:
            if isinstance(widget, DataTable):
                widget.set_interacting(False)
        self.refresh()

    def refresh(self, *, animate=False):
        datasets = {}
        def rows_for(identity):
            if identity not in datasets:
                datasets[identity] = filtered_rows(self.document, identity, self.state)
            return datasets[identity]
        for node, widget in self.displays:
            if isinstance(node, Metric):
                rows = rows_for(node.binding.dataset) if node.binding else []
                value = metric_value(node, rows)
                widget.setText(format_value(value, node.format) + (" " + node.unit if node.unit else ""))
                widget.setAccessibleName(node.label + ": " + ("—" if value is None else str(value)) + " " + node.unit)
                widget.setToolTip("—" if value is None else str(value))
            elif isinstance(widget, LinePlot):
                widget.set_rows(rows_for(node.dataset), animate=animate)
            else:
                widget.set_rows(rows_for(node.dataset), animate=animate and not self._sliding)

    def hideEvent(self, event):  # noqa: N802
        self._refresh_timer.stop()
        self._sliding.clear()
        self.refresh()
        for _, widget in self.displays:
            if isinstance(widget, DataTable):
                widget.set_interacting(False)
        super().hideEvent(event)

    def set_available_width(self, width):
        if hasattr(self.root, "set_available_width"):
            self.root.set_available_width(width)
        self.updateGeometry()
