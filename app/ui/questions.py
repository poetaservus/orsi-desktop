"""Native mixed question form rendered inside the existing composer."""
from __future__ import annotations
from app.ui.localization import ui_text, UiText, QCheckBox, QFrame, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QRadioButton, QScrollArea, QWidget


from app.ui.theme_runtime import apply_theme_style
from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtGui import QFont, QKeySequence, QShortcut, QTextLayout, QTextOption
from PySide6.QtWidgets import (QButtonGroup, QHBoxLayout, QSizePolicy, QStyle, QStyleOptionButton, QVBoxLayout, QGraphicsOpacityEffect, QWidget as QtWidget)

from app.conversation.questions import Question, QuestionBatch, format_answers
from app.ui.inputs import ScrollSafeComboBox
from app.ui.motion import install_smooth_scroll


def plain_label(text, parent):
    label = QLabel(text, parent)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


class _WrappingChoice:
    """Let native choice labels wrap while keeping their keyboard behavior."""

    def __init__(self, text, parent=None):
        self._label = text
        super().__init__(text.replace("&", "&&"), parent)
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def _lines(self, width):
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.rect.setWidth(max(1, width))
        contents = (QStyle.SubElement.SE_RadioButtonContents if isinstance(self, QRadioButton)
                    else QStyle.SubElement.SE_CheckBoxContents)
        width = max(1, self.style().subElementRect(contents, option, self).width() - 4)
        lines = []
        text_label = self._label.resolve() if isinstance(self._label, UiText) else self._label
        for paragraph in text_label.split("\n"):
            encoded = paragraph.encode("utf-16-le")
            text = QTextLayout(paragraph, self.font())
            options = QTextOption()
            options.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
            text.setTextOption(options)
            text.beginLayout()
            while (line := text.createLine()).isValid():
                line.setLineWidth(width)
                start, end = line.textStart(), line.textStart() + line.textLength()
                lines.append(encoded[start * 2:end * 2].decode("utf-16-le").rstrip())
            text.endLayout()
            if not paragraph:
                lines.append("")
        return lines

    def heightForWidth(self, width):  # noqa: N802
        return max(32, len(self._lines(width)) * self.fontMetrics().lineSpacing() + 8)

    def minimumSizeHint(self):  # noqa: N802
        return QSize(64, 32)

    def sizeHint(self):  # noqa: N802
        return QSize(super().sizeHint().width(), self.heightForWidth(self.width()))

    def _wrap(self):
        text = "\n".join(self._lines(self.width())).replace("&", "&&")
        if text != self.text():
            self.setText(text)

    def resizeEvent(self, event):  # noqa: N802
        self._wrap()
        super().resizeEvent(event)

    def changeEvent(self, event):  # noqa: N802
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange, QEvent.Type.LanguageChange):
            self._wrap()
            self.updateGeometry()


class QuestionRadioButton(_WrappingChoice, QRadioButton):
    pass


class QuestionCheckBox(_WrappingChoice, QCheckBox):
    pass


class QuestionField(QWidget):
    changed = Signal()

    def __init__(self, question: Question, number: int, parent=None, *, display_title=None):
        super().__init__(parent)
        self.question = question
        title_text = question.title if display_title is None else display_title
        self.setAccessibleName(title_text)
        self.buttons = []
        self.other_button = self.other_text = self.editor = self.combo = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 16)
        layout.setSpacing(8)
        title = plain_label(ui_text('{value_0}. {value_1}', value_0=number, value_1=title_text), self)
        title.setObjectName("questionTitle")
        layout.addWidget(title)
        if question.kind == "multi" or not question.required:
            detail = (ui_text("Select multiple (optional)") if not question.required else ui_text("Select multiple")) if question.kind == "multi" else ui_text("Optional")
            hint = plain_label(detail, self)
            hint.setObjectName("questionHint")
            layout.addWidget(hint)
        self.group = QButtonGroup(self)
        self.group.setExclusive(question.kind != "multi")
        if question.kind == "text":
            self.editor = QPlainTextEdit(self)
            self.editor.setPlaceholderText(ui_text('Type your answer here…'))
            self.editor.setAccessibleName(title_text)
            self.editor.setFixedHeight(96)
            self.editor.textChanged.connect(self.changed)
            layout.addWidget(self.editor)
        elif question.kind == "dropdown" or question.kind == "single" and len(question.options) > 5:
            self.combo = ScrollSafeComboBox(self)
            self.combo.setAccessibleName(question.title)
            self.combo.addItem(ui_text('Select an option…'), None)
            for option in question.options:
                self.combo.addItem(option.label, option.id)
            if question.allow_other:
                self.combo.addItem(ui_text('Something else…'), "__other__")
            self.combo.currentIndexChanged.connect(self._changed)
            layout.addWidget(self.combo)
        else:
            button_type = QuestionCheckBox if question.kind == "multi" else QuestionRadioButton
            for option in question.options:
                button = button_type(option.label, self)
                button.setAccessibleName(option.label)
                button.setToolTip(option.label)
                self.buttons.append(button)
                self.group.addButton(button)
                button.toggled.connect(self._changed)
                layout.addWidget(button)
            if question.allow_other:
                self.other_button = button_type(ui_text("Something else…"), self)
                self.group.addButton(self.other_button)
                self.other_button.toggled.connect(self._changed)
                layout.addWidget(self.other_button)
        if question.allow_other:
            self.other_text = QLineEdit(self)
            self.other_text.setPlaceholderText(ui_text('Your answer…'))
            self.other_text.setAccessibleName(ui_text("{title}: custom answer", title=question.title))
            self.other_text.setMaxLength(8000)
            self.other_text.hide()
            self.other_text.textChanged.connect(self.changed)
            layout.addWidget(self.other_text)

    def _changed(self, *_):
        if self.other_text is not None:
            self.other_text.setVisible(self._other_selected())
        self.changed.emit()

    def _other_selected(self):
        return (self.combo is not None and self.combo.currentData() == "__other__" or
                self.other_button is not None and self.other_button.isChecked())

    def values(self) -> tuple[str, ...]:
        if self.editor is not None:
            text = self.editor.toPlainText().strip()
            return (text,) if text else ()
        if self.combo is not None:
            index = self.combo.currentIndex() - 1
            values = [self.question.options[index].label] if 0 <= index < len(self.question.options) else []
        else:
            values = [option.label for option, button in zip(self.question.options, self.buttons) if button.isChecked()]
        if self._other_selected() and self.other_text.text().strip():
            values.append(self.other_text.text().strip())
        return tuple(values)

    def complete(self):
        return not (self._other_selected() and not self.other_text.text().strip()) and (
            not self.question.required or bool(self.values()))


class QuestionComposer(QFrame):
    send_requested = Signal()
    chat_requested = Signal()

    def __init__(self, batch: QuestionBatch, parent=None):
        super().__init__(parent)
        self.batch = batch
        self.reveal_effect = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self.reveal_effect)
        self.reveal_effect.setOpacity(1.)
        self.reveal_effect.setEnabled(False)
        self.setObjectName("questionComposer")
        font = self.font()
        font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
        font.setHintingPreference(QFont.HintingPreference.PreferVerticalHinting)
        self.setFont(font)
        apply_theme_style(self, QUESTION_STYLE)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 16, 22, 16)
        layout.setSpacing(10)
        header = QHBoxLayout()
        title = plain_label(ui_text('O.R.S.I. / Questions'), self)
        title.setObjectName("questionsHeader")
        header.addWidget(title, 1)
        self.required_count = plain_label("", self)
        self.required_count.setObjectName("questionHint")
        header.addWidget(self.required_count)
        layout.addLayout(header)
        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setMinimumHeight(0)
        self.body = QWidget(self.scroll)
        body_layout = QVBoxLayout(self.body)
        body_layout.setContentsMargins(0, 0, 6, 0)
        body_layout.setSpacing(0)
        self.fields = {}
        for number, question in enumerate(batch.questions, 1):
            separator = QFrame(self.body)
            separator.setObjectName("questionDivider")
            separator.setFixedHeight(1)
            body_layout.addWidget(separator)
            field = QuestionField(question, number, self.body)
            self.fields[question.id] = field
            field.changed.connect(self.refresh)
            body_layout.addWidget(field)
        extra = QuestionField(Question(id="additional", title="Additional information", kind="text", required=False),
                              len(batch.questions) + 1, self.body, display_title=ui_text("Additional information"))
        self.additional = extra.editor
        self._text_answers = [field.editor for field in self.fields.values() if field.editor is not None]
        self._text_answers.append(self.additional)
        extra.changed.connect(self.refresh)
        body_layout.addWidget(extra)
        body_layout.addStretch(1)
        self.scroll.setWidget(self.body)
        install_smooth_scroll(self.scroll)
        layout.addWidget(self.scroll, 1)
        footer = QHBoxLayout()
        self.chat_button = QPushButton(ui_text('Answer in chat'), self)
        self.chat_button.clicked.connect(self.chat_requested)
        footer.addWidget(self.chat_button)
        self.hint = plain_label("", self)
        self.hint.setObjectName("questionHint")
        footer.addWidget(self.hint, 1)
        self.send = QPushButton(ui_text('Send'), self)
        self.send.setObjectName("questionsSend")
        self.send.setAccessibleName(ui_text('Send answers'))
        self.send.clicked.connect(self._submit)
        footer.addWidget(self.send)
        layout.addLayout(footer)
        for keys, action in (("Ctrl+Return", self._submit), ("Ctrl+Enter", self._submit),
                             ("Escape", self.chat_requested.emit)):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(action)
        first = next(iter(self.fields.values()))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFocusProxy(first.editor or first.combo or first.buttons[0])
        for control in (self, *self.findChildren(QtWidget)):
            # Popup windows retain their native choice-confirmation handling.
            if control.window() is self.window():
                control.installEventFilter(self)
        self.refresh()

    def eventFilter(self, watched, event):  # noqa: N802
        if event.type() == QEvent.Type.KeyPress and watched in self._text_answers:
            key, modifiers = event.key(), event.modifiers()
            if key == Qt.Key.Key_Tab and modifiers == Qt.KeyboardModifier.NoModifier:
                step = 1
            elif (key == Qt.Key.Key_Backtab and modifiers == Qt.KeyboardModifier.NoModifier
                  or key in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab) and modifiers == Qt.KeyboardModifier.ShiftModifier):
                step = -1
            else:
                step = 0
            if step:
                index = self._text_answers.index(watched) + step
                if 0 <= index < len(self._text_answers):
                    target = self._text_answers[index]
                    reason = Qt.FocusReason.TabFocusReason if step > 0 else Qt.FocusReason.BacktabFocusReason
                    target.setFocus(reason)
                    self.scroll.ensureWidgetVisible(target)
                    return True
                # Leave the text-only sequence at either end using native focus traversal.
                self.focusNextPrevChild(step > 0)
                return True
        if (event.type() == QEvent.Type.KeyPress
                and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and event.modifiers() in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.KeypadModifier)):
            # An open choice popup owns Enter until its selection is confirmed.
            if any(field.combo is not None and field.combo.view().isVisible() for field in self.fields.values()):
                return super().eventFilter(watched, event)
            if not event.isAutoRepeat():
                self._submit()
            return True
        return super().eventFilter(watched, event)

    def desired_height(self, available):
        return min(max(180, available), max(280, self.body.sizeHint().height() + 112))

    def refresh(self):
        remaining = sum(field.question.required and not field.complete() for field in self.fields.values())
        try:
            self.answer_text()
            valid = all(field.complete() for field in self.fields.values())
        except ValueError:
            valid = False
        self.required_count.setText(ui_text('{value_0} required', value_0=remaining) if remaining else ui_text('Ready') if valid else ui_text('Check answers'))
        self.hint.setText(ui_text('Complete required questions to continue') if remaining else
                          ui_text('Ready to send') if valid else ui_text('Check your answers'))
        self.send.setEnabled(valid and self.isEnabled())

    def _submit(self):
        self.refresh()
        if self.send.isEnabled():
            self.send_requested.emit()

    def answer_text(self):
        if not all(field.complete() for field in self.fields.values()):
            raise ValueError("Complete required questions to continue.")
        return format_answers(self.batch, {id: field.values() for id, field in self.fields.items()},
                              self.additional.toPlainText())


QUESTION_STYLE = """
QFrame#questionComposer, QFrame#questionComposer QWidget { background: transparent; color: #dedee0; font-family: Saira; font-size: 16px; }
QFrame#questionComposer QLabel { border: none; font-size: 16px; }
QFrame#questionComposer QLabel#questionsHeader { font-size: 16px; font-weight: 500; }
QFrame#questionComposer QLabel#questionTitle { font-size: 18px; font-weight: 500; }
QFrame#questionComposer QLabel#questionHint { color: #a8adb6; font-size: 16px; font-weight: 400; }
QFrame#questionDivider { background: #373c43; border: none; }
QFrame#questionComposer QRadioButton, QFrame#questionComposer QCheckBox { spacing: 10px; min-height: 32px; border: none; outline: none; }
QFrame#questionComposer QRadioButton::indicator, QFrame#questionComposer QCheckBox::indicator {
    width: 16px; height: 16px; border: 1px solid #626b7a; background: #282c32;
}
QFrame#questionComposer QRadioButton::indicator { border-radius: 9px; }
QFrame#questionComposer QRadioButton::indicator:checked { background: #eeeeef; border-color: #85888c; }
QFrame#questionComposer QCheckBox::indicator { border-radius: 3px; }
QFrame#questionComposer QCheckBox::indicator:checked { background: #eeeeef; border-color: #eeeeef; }
QFrame#questionComposer QPlainTextEdit, QFrame#questionComposer QLineEdit, QFrame#questionComposer QComboBox {
    background: #292d36; color: #dedee0; border: 1px solid #4b505d; border-radius: 10px; padding: 8px;
}
QFrame#questionComposer QLineEdit, QFrame#questionComposer QComboBox { min-height: 26px; }
QFrame#questionComposer QComboBox { border-radius: 18px; }
QFrame#questionComposer QComboBox::drop-down { border: none; width: 28px; margin-right: 6px; }
QFrame#questionComposer QComboBox QAbstractItemView { background: #292d36; selection-background-color: #414753; }
QFrame#questionComposer QScrollBar:vertical { background: transparent; width: 5px; margin: 0; }
QFrame#questionComposer QScrollBar::handle:vertical { background: #41444a; border-radius: 2px; min-height: 24px; }
QFrame#questionComposer QScrollBar::add-line:vertical, QFrame#questionComposer QScrollBar::sub-line:vertical { height: 0; }
QFrame#questionComposer QScrollBar::add-page:vertical, QFrame#questionComposer QScrollBar::sub-page:vertical { background: transparent; }
QFrame#questionComposer QPushButton { background: transparent; border: none; font-size: 16px; font-weight: 400; min-height: 24px; padding: 8px 12px; border-radius: 18px; }
QFrame#questionComposer QPushButton:hover { background: #454852; }
QFrame#questionComposer QPushButton:pressed { background: #2c2e35; }
QFrame#questionComposer QPushButton#questionsSend { background: #373c43; min-width: 55px; }
QFrame#questionComposer QPushButton:disabled { color: #777a80; }
QFrame#questionComposer QPushButton:focus, QFrame#questionComposer QComboBox:focus,
QFrame#questionComposer QLineEdit:focus, QFrame#questionComposer QPlainTextEdit:focus { border: 1px solid #b6bac3; }
"""
