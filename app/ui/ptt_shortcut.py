"""Application-scoped, single-chord push-to-talk shortcuts."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence


def ptt_shortcut(value):
    sequence = QKeySequence.fromString(value, QKeySequence.SequenceFormat.PortableText)
    reserved = {Qt.Key.Key_unknown, Qt.Key.Key_Escape, Qt.Key.Key_Return, Qt.Key.Key_Enter,
                Qt.Key.Key_Tab, Qt.Key.Key_Backtab, Qt.Key.Key_Alt, Qt.Key.Key_Control,
                Qt.Key.Key_Meta, Qt.Key.Key_Shift}
    if sequence.count() != 1 or sequence[0].key() in reserved or sequence[0].key() == 0:
        raise ValueError("Choose a key or combination that is free in the composer.")
    portable = sequence.toString(QKeySequence.SequenceFormat.PortableText)
    if portable in {"Alt+F4", "Alt+Space", "Ctrl+Space", "Ctrl+A", "Ctrl+C", "Ctrl+V",
                    "Ctrl+X", "Ctrl+Y", "Ctrl+Z", "Ctrl+Shift+Z"}:
        raise ValueError("That shortcut is reserved by the app or window. Choose another.")
    return sequence[0], portable
