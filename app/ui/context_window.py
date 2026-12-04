from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QPainter, QPen

from app.ui.localization import QWidget, ui_extra, ui_text
from app.ui.theme_runtime import theme_color


class ContextGauge(QWidget):
    """Text-free indicator of a forecast or selected active request budget."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("contextGauge")
        self.setFixedSize(26, 26)
        self.setAccessibleName(ui_text("Context Window"))
        self.clear()

    def clear(self, reason=None):
        self.used_tokens = self.context_limit = 0
        tooltip = reason or ui_extra("Context estimate unavailable")
        self._reading_tooltip = tooltip
        self.setToolTip(tooltip)
        self.setAccessibleDescription(tooltip)
        self.update()

    def set_estimate(self, used_tokens, context_limit, *, draft_tokens=0, reserves=0,
                     active=False, compaction_pending=False, basis=None):
        if context_limit <= 0:
            self.clear()
            return
        self.used_tokens = max(0, used_tokens)
        self.context_limit = context_limit
        tooltip = ui_extra(
            "Estimated next request: {percent}% ({used} of {limit} tokens)\n"
            "Draft: {draft} · Reply and safety reserves: {reserves}\n"
            "Remaining: {remaining} tokens",
            percent=round(100 * self.used_tokens / context_limit),
            used=f"{self.used_tokens:,}", limit=f"{context_limit:,}",
            draft=f"{draft_tokens:,}", reserves=f"{reserves:,}",
            remaining=f"{max(0, context_limit - self.used_tokens):,}",
        )
        if basis in ("latest_usage", "latest_estimate"):
            tooltip = ui_extra(
                "Latest request context: {percent}% ({used} of {limit} tokens)\n"
                "Draft: {draft} tokens (estimate)\nRemaining: {remaining} tokens",
                percent=round(100 * self.used_tokens / context_limit),
                used=f"{self.used_tokens:,}", limit=f"{context_limit:,}", draft=f"{draft_tokens:,}",
                remaining=f"{max(0, context_limit - self.used_tokens):,}",
            )
            tooltip += "\n" + (ui_extra("Based on reported input and output usage.") if basis == "latest_usage" else
                ui_extra("Estimated; includes {reserves} tokens for reply and safety reserves.", reserves=f"{reserves:,}"))
        elif active:
            tooltip = ui_extra(
                "Active request estimate: {percent}% ({used} of {limit} tokens)\n"
                "Reply and safety reserves: {reserves}\nRemaining: {remaining} tokens",
                percent=round(100 * self.used_tokens / context_limit),
                used=f"{self.used_tokens:,}", limit=f"{context_limit:,}", reserves=f"{reserves:,}",
                remaining=f"{max(0, context_limit - self.used_tokens):,}",
            )
        elif compaction_pending:
            tooltip = ui_extra(
                "Estimated next request before automatic compaction: {percent}% ({used} of {limit} tokens)\n"
                "Draft: {draft} · Reply and safety reserves: {reserves}\n"
                "Remaining: {remaining} tokens\nAutomatic compaction may reduce this before sending.",
                percent=round(100 * self.used_tokens / context_limit),
                used=f"{self.used_tokens:,}", limit=f"{context_limit:,}",
                draft=f"{draft_tokens:,}", reserves=f"{reserves:,}",
                remaining=f"{max(0, context_limit - self.used_tokens):,}",
            )
        self._reading_tooltip = tooltip
        self.setToolTip(tooltip)
        self.setAccessibleDescription(tooltip)
        self.update()

    def set_preparing(self):
        """Retain the reading while the next request's context is being selected."""
        tooltip = ui_extra("Preparing request context…") + "\n" + self._reading_tooltip
        self.setToolTip(tooltip)
        self.setAccessibleDescription(tooltip)

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        ring = QRectF(self.rect()).adjusted(4, 4, -4, -4)
        pen = QPen(theme_color(self, "#4b505d", "composer_border"), 2.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawEllipse(ring)
        if self.used_tokens:
            pen.setColor(theme_color(self, "#2475ef", "accent"))
            painter.setPen(pen)
            if self.used_tokens >= self.context_limit:
                painter.drawEllipse(ring)
            else:
                span = round(360 * 16 * self.used_tokens / self.context_limit)
                painter.drawArc(ring, 90 * 16, -max(1, span))
