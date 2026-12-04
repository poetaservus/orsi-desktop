"""Small Settings catalog browser; the provider service owns all network work."""
from PySide6.QtCore import QTimer, Signal, Qt
from PySide6.QtWidgets import QHBoxLayout, QListWidget, QListWidgetItem, QVBoxLayout

from app.ui.localization import QLabel, QLineEdit, QPushButton, QWidget, ui_text


class ApiModelsPanel(QWidget):
    catalog_changed = Signal()

    def __init__(self, inference, ensure_ready, parent=None):
        super().__init__(parent)
        self.cloud = getattr(inference, "cloud", inference)
        self.discovery = getattr(self.cloud, "model_discovery", None)
        self.ensure_ready = ensure_ready
        self._signature, self._revision, self._revoked = None, None, False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.addWidget(QLabel(ui_text("All API models")))
        controls = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText(ui_text("Search model IDs"))
        self.search.setAccessibleName(ui_text("Search API models"))
        self.search.setMaxLength(512)
        self.refresh_button = QPushButton(ui_text("Refresh"))
        self.refresh_button.setAccessibleName(ui_text("Refresh API models"))
        controls.addWidget(self.search, 1)
        controls.addWidget(self.refresh_button)
        layout.addLayout(controls)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.models = QListWidget()
        self.models.setObjectName("apiModels")
        self.models.setAccessibleName(ui_text("API model catalog"))
        self.models.setMinimumHeight(150)
        self.models.setMaximumHeight(250)
        self.models.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.models.setWordWrap(True)
        layout.addWidget(self.models)
        self.search.textChanged.connect(lambda: self._render(force=True))
        self.refresh_button.clicked.connect(self._refresh)
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self._poll)

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        if self.discovery is not None and not self._revoked:
            self.timer.start()
            if self.cloud.has_api_key:
                self.discovery.refresh()
            self._render(force=True)

    def revoke(self):
        if self.discovery is not None and not self._revoked:
            self.discovery.remember()
        self._revoked = True
        self.timer.stop()
        self.models.clear()
        self.search.clear()
        self.status.clear()
        self.setEnabled(False)

    def _refresh(self):
        if self._revoked or self.discovery is None or not self.ensure_ready():
            return
        self.discovery.refresh(force=True)
        self.timer.start()
        self._render(force=True)

    def _poll(self):
        if self._revoked or self.discovery is None:
            return
        snapshot = self.discovery.snapshot()
        if self.isVisible() and self.cloud.has_api_key and not snapshot.complete and not snapshot.error:
            self.discovery.refresh()
        self._render()
        if not self.isVisible() and not snapshot.loading:
            self.timer.stop()

    def _render(self, *, force=False):
        if self._revoked or self.discovery is None:
            return
        snapshot = self.discovery.snapshot(include_saved=True)
        signature = (snapshot.revision, snapshot.loading, snapshot.stale, snapshot.cached, self.cloud.active_model)
        if signature == self._signature and not force:
            return
        self._signature = signature
        saved = self.discovery.remember()
        self.refresh_button.setEnabled(not snapshot.loading)
        entries = self.cloud.catalog.view(snapshot)
        if snapshot.loading:
            message = ui_text("Refreshing API models…")
        elif snapshot.error:
            reasons = {"authentication": "Enter the API key for this connection to list its models.",
                "permission": "This key cannot list models. Configured chat choices are still available.",
                "rate_limit": "Model listing was rate-limited. Try Refresh later.",
                "timeout": "Model listing timed out. Try Refresh again.",
                "malformed_response": "The API model listing was invalid or exceeded its limits."}
            message = ui_text(reasons.get(snapshot.error, "Could not refresh API models. Try again later."))
        elif snapshot.complete:
            chat_count = sum(entry["listed"] is True and entry["support"] == "Compatible chat" for entry in entries)
            summary = ("{count} saved API models · {chat_count} available in Cloud Model." if snapshot.cached else
                       "{count} API models listed · {chat_count} available in Cloud Model.")
            message = ui_text(summary,
                              count=len(snapshot.models), chat_count=chat_count)
        else:
            message = ui_text("Connect to list API models. Configured choices appear below.")
        if snapshot.fetched_at:
            message = str(message) + "\n" + str(ui_text("Last updated: {time}", time=snapshot.fetched_at))
            if snapshot.stale:
                message += " · " + str(ui_text("Stale"))
        if not saved:
            message = str(message) + "\n" + str(ui_text("Could not save this model list to the profile."))
        notice = self.cloud.catalog.selection_notice
        if notice:
            message = str(message) + "\n" + str(ui_text(notice))
        self.status.setText(message)
        scroll = self.models.verticalScrollBar().value()
        selected = self.models.currentItem()
        selected_id = selected.data(Qt.ItemDataRole.UserRole) if selected else None
        self.models.clear()
        query = self.search.text().casefold()
        for entry in entries:
            if query not in entry["id"].casefold():
                continue
            if snapshot.cached:
                access = "Saved list" if entry["listed"] else "Configured"
            else:
                access = ("Listed" if entry["listed"] else "Not listed by this connection") if entry["listed"] is not None else "Configured"
            label = " · ".join((entry["id"], str(ui_text(entry["role"])), str(ui_text(entry["support"])), str(ui_text(access))))
            if entry["shutdown_date"]:
                label += " · " + str(ui_text("Shutdown: {date}", date=entry["shutdown_date"]))
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, entry["id"])
            item.setToolTip(label)
            self.models.addItem(item)
            if entry["id"] == selected_id:
                self.models.setCurrentItem(item)
        self.models.verticalScrollBar().setValue(scroll)
        if snapshot.revision != self._revision:
            self._revision = snapshot.revision
            self.catalog_changed.emit()
