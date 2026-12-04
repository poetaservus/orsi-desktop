from __future__ import annotations
from app.ui.localization import ui_extra, ui_text, QFrame, QLabel, QPlainTextEdit, QWidget


from dataclasses import dataclass
from math import ceil
from time import monotonic
from typing import Callable

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QVBoxLayout)
from app.ui.motion import install_smooth_scroll


@dataclass(frozen=True, slots=True)
class ApprovalSpec:
    title: str
    content_kind: str


_SPECS = {
    "web.search": ApprovalSpec("Send these terms to DuckDuckGo?", "egress"),
    "web.read": ApprovalSpec("Request this public page?", "egress"),
    "filesystem.edit_text": ApprovalSpec("Apply text edit?", "path_and_content"),
    "filesystem.mkdir": ApprovalSpec("Create folder?", "path"),
    "filesystem.copy": ApprovalSpec("Copy file?", "details"),
    "filesystem.move": ApprovalSpec("Move file?", "details"),
    "filesystem.trash": ApprovalSpec("Send to Recycle Bin?", "details"),
    "filesystem.write_text": ApprovalSpec("Write file?", "path_and_content"),
    "application.launch": ApprovalSpec("Launch application?", "details"),
    "shell.run": ApprovalSpec("Run shell command?", "details"),
    "project.verify": ApprovalSpec("Run project verification?", "details"),
    "project.inspect": ApprovalSpec("Inspect this project?", "details"),
    "deploy.publish": ApprovalSpec("Publish website?", "details"),
    "deploy.rollback": ApprovalSpec("Restore website backup?", "details"),
}


class InlineApproval(QFrame):
    """Review one exact operation in the composer, without a modal window."""

    def __init__(self, parent: QWidget, service, record, spec: ApprovalSpec,
                 on_finished: Callable[[], None]):
        super().__init__(parent)
        self.setObjectName("inlineApproval")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._service = service
        self._record = record
        self._on_finished = on_finished
        self._finished = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 12, 22, 12)
        layout.setSpacing(6)
        title = QLabel(ui_text(spec.title), self)
        title.setObjectName("approvalTitle")
        layout.addWidget(title)
        if spec.content_kind in {"path", "path_and_content"} and record.resource:
            path = self._add_preview(layout, "approvalPath", record.resource)
            path.setMaximumHeight(54)
        if spec.content_kind == "path_and_content":
            label = "Exact diff" if record.capability == "filesystem.edit_text" else "File content"
            layout.addWidget(QLabel(ui_text(label), self))
            self._add_preview(layout, "approvalContent", record.approval_preview)
        elif spec.content_kind in {"details", "egress"}:
            self._add_preview(layout, "approvalDetails", record.approval_preview)
        self._hint = QLabel(self)
        self._hint.setObjectName("approvalHint")
        self._remaining_seconds = None
        self._update_hint()
        layout.addWidget(self._hint)

        self._shortcuts = []
        for key, approved in ((Qt.Key.Key_Return, True), (Qt.Key.Key_Enter, True),
                              (Qt.Key.Key_Escape, False)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(lambda value=approved: self.finish(value))
            self._shortcuts.append(shortcut)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(100)

    def _add_preview(self, layout, name, text):
        preview = QPlainTextEdit(self)
        preview.setObjectName(name)
        preview.setReadOnly(True)
        install_smooth_scroll(preview)
        preview.setPlainText(text)
        layout.addWidget(preview, 1)
        return preview

    def _refresh(self) -> None:
        try:
            pending = self._service.approval_status(self._record.approval_id) == "pending"
        except (LookupError, ValueError):
            pending = False
        if pending:
            self._update_hint()
        else:
            self.finish(False)

    def _update_hint(self) -> None:
        remaining = max(0, ceil(self._record.expires_at - monotonic()))
        if remaining == self._remaining_seconds:
            return
        self._remaining_seconds = remaining
        minutes, seconds = divmod(remaining, 60)
        self._hint.setText(ui_extra("{keys} · {minutes}:{seconds:02d} to approve",
                                    keys=ui_text("Enter to approve · Esc to abort"),
                                    minutes=minutes, seconds=seconds))

    def finish(self, approved: bool) -> None:
        if self._finished:
            return
        self._finished = True
        self._timer.stop()
        for shortcut in self._shortcuts:
            shortcut.setEnabled(False)
        try:
            # The service rechecks expiry and binds this decision to the exact call.
            self._service.resolve_approval(self._record.approval_id, approved)
        finally:
            self._on_finished()
            self.deleteLater()

    def reject(self) -> None:
        self.finish(False)


def create_inline_approval(parent: QWidget, service, record,
                           on_finished: Callable[[], None]) -> InlineApproval | None:
    spec = _SPECS.get(getattr(record, "capability", None))
    if spec is None or (spec.content_kind != "egress" and not getattr(record, "resource", None)):
        service.resolve_approval(record.approval_id, False)
        return None
    if spec.content_kind != "path" and not isinstance(getattr(record, "approval_preview", None), str):
        service.resolve_approval(record.approval_id, False)
        return None
    if spec.content_kind == "egress" and not record.approval_preview.strip():
        service.resolve_approval(record.approval_id, False)
        return None
    if service.approval_status(record.approval_id) != "pending":
        return None
    return InlineApproval(parent, service, record, spec, on_finished)
