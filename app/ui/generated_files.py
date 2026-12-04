"""Small native receipt card; checks saved identity/bytes off the GUI thread."""
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFrame, QHBoxLayout, QVBoxLayout, QLabel, QPushButton

from app.conversation.generated_files import GeneratedFile
from app.ui.theme_runtime import apply_theme_style


class _Signals(QObject):
    checked = Signal(object)


class _Check(QRunnable):
    def __init__(self, receipt):
        super().__init__()
        self.receipt, self.signals = receipt, _Signals()

    def run(self):
        try:
            path = self.receipt.checked_path()
        except Exception:
            path = None
        self.signals.checked.emit(path)


class GeneratedFileCard(QFrame):
    def __init__(self, receipt):
        super().__init__()
        self.receipt = GeneratedFile.model_validate(receipt)
        self.setObjectName("generatedFileCard")
        apply_theme_style(self, "QFrame#generatedFileCard {background: #243247; border: 1px solid #40536d; border-radius: 10px;}")
        layout = QVBoxLayout(self)
        title = QLabel(self.receipt.filename)
        from PySide6.QtCore import Qt
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setWordWrap(True)
        apply_theme_style(title, "color: #dce2ee; font-size: 14px; background: transparent; border: none;")
        layout.addWidget(title)
        self._saved_status='Saved · byte integrity verified'+(' · structure checked' if self.receipt.verification=='structure' else '')
        if self.receipt.calculation!='not_checked':self._saved_status+=' · calculated ('+self.receipt.calculation+')'
        if self.receipt.layout=='rendered':self._saved_status+=' · rendered PDF'
        self.status = QLabel(f"{self.receipt.bytes:,} bytes · {self._saved_status}")
        self.status.setWordWrap(True)
        apply_theme_style(self.status, "color: #b1b8c8; font-size: 12px; background: transparent; border: none;")
        layout.addWidget(self.status)
        buttons = QHBoxLayout()
        self.open_button = QPushButton("Open")
        self.folder_button = QPushButton("Show folder")
        for button in (self.open_button, self.folder_button):
            apply_theme_style(button, "QPushButton {color: #dce2ee; background: #243247; border: 1px solid #40536d; border-radius: 5px; padding: 5px 10px;} QPushButton:hover {background: #2d4059;}")
        buttons.addWidget(self.open_button); buttons.addWidget(self.folder_button); buttons.addStretch()
        layout.addLayout(buttons)
        self.open_button.clicked.connect(lambda: self._check(False))
        self.folder_button.clicked.connect(lambda: self._check(True))
        self._checks = set()

    def _check(self, folder):
        self.open_button.setEnabled(False); self.folder_button.setEnabled(False)
        self.status.setText("Checking saved file…")
        worker = _Check(self.receipt)
        self._checks.add(worker)
        worker.signals.checked.connect(lambda path: self._checked(worker, path, folder))
        QThreadPool.globalInstance().start(worker)

    def _checked(self, worker, path, folder):
        self._checks.discard(worker)
        try:
            self.open_button.setEnabled(True); self.folder_button.setEnabled(True)
            if not self.isVisible():
                self.status.setText("File check finished. Click to open when ready.")
                return  # Profile lock/clear/window close cannot launch a pending result.
        except RuntimeError:
            return
        if path is None:
            self.status.setText("The saved file changed or is unavailable. Open it from its folder after checking it.")
            return
        self.status.setText(self._saved_status)
        from app.security.confidentiality import restricted_local
        if restricted_local():
            self.status.setText("Opening other apps is disabled for this Restricted Local launch.")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent if folder else path)))
