"""One control palette for Settings pages and their app-owned dialogs."""
from pathlib import Path
import re


CONTROL_SURFACE = "#243247"
DEPLOYMENT_DIALOG_GRADIENT = "qlineargradient(x1:0, y1:1, x2:1, y2:0, stop:0 #090c15, stop:1 #1d2637)"
SETTINGS_LINE = "rgba(214, 214, 214, 42)"
SETTINGS_BORDER = "#505050"
SETTINGS_BORDER_HOVER = "#686868"
SETTINGS_BORDER_FOCUS = "#888888"
SETTINGS_BACKDROP_BLUR_RADIUS = 18
SETTINGS_BACKDROP_TINT_ALPHA = 160


def settings_list_style(*selectors):
    """The installed-skills list surface, shared by matching Settings lists."""
    roots = ", ".join(selectors)
    items = ", ".join(selector + "::item" for selector in selectors)
    selected = ", ".join(selector + "::item:selected" for selector in selectors)
    return f"""
{roots} {{ background: transparent; border: 1px solid {SETTINGS_LINE}; border-radius: 8px; padding: 4px; }}
{items} {{ padding: 10px; border: none; border-radius: 6px; }}
{selected} {{ background: #3b5675; border-radius: 8px; }}
"""


def settings_typography(widget, source):
    """Enlarge only the full-window Settings view, retaining each original style source."""
    while widget is not None:
        step = getattr(widget, "settings_font_step", 0)
        if step:
            return re.sub(r"(font-size\s*:\s*)(\d+)(px\b)",
                          lambda match: f"{match[1]}{int(match[2]) + step}{match[3]}", source)
        if widget.isWindow():
            break  # App-owned dialogs keep their established typography.
        widget = widget.parentWidget()
    return source


def settings_input_style(*selectors, font_size=14):
    """The shared Settings input surface, also used by conversation search."""
    fields = ", ".join(selectors)
    focused = ", ".join(selector + ":focus" for selector in selectors)
    return f"""
{fields} {{
 background: {CONTROL_SURFACE}; color: #e4e5eb; border: 1px solid {SETTINGS_BORDER};
 border-radius: 4px; padding: 5px 8px; font-size: {font_size}px;
 selection-background-color: #3b5675; selection-color: #f4f6fb; outline: none;
}}
{focused} {{ border-color: {SETTINGS_BORDER_FOCUS}; }}
"""


def settings_control_style(*roots):
    def select(*widgets):
        return ", ".join(f"{root} {widget}" for root in roots for widget in widgets)

    chevron = (Path(__file__).with_name("assets") / "settings_chevron.svg").as_posix()
    check = (Path(__file__).with_name("assets") / "check.svg").as_posix()
    return f"""
{select('QPushButton')} {{
 background: {CONTROL_SURFACE}; color: #e4e5eb; border: 1px solid {SETTINGS_BORDER};
 border-radius: 6px; padding: 6px 10px; font-size: 14px; outline: none;
}}
{select('QPushButton:hover', 'QPushButton:focus')} {{ background: #2d4059; border-color: {SETTINGS_BORDER_HOVER}; }}
{select('QPushButton:pressed')} {{ background: #1c2a3f; }}
{select('QPushButton:focus')} {{ border-color: {SETTINGS_BORDER_FOCUS}; }}
{select('QPushButton:disabled')} {{ background: {CONTROL_SURFACE}; color: #a2afc1; border-color: #3d3d3d; }}
{settings_input_style(*(f'{root} {widget}' for root in roots for widget in
    ('QComboBox', 'QLineEdit', 'QSpinBox', 'QDoubleSpinBox', 'QTextEdit', 'QPlainTextEdit', 'QListWidget')))}
{select('QComboBox')} {{ padding-right: 26px; }}
{select('QComboBox:hover')} {{ border-color: {SETTINGS_BORDER_FOCUS}; }}
{select('QComboBox:disabled')} {{ color: #a2afc1; border-color: #3d3d3d; }}
{select('QComboBox::drop-down')} {{ width: 24px; border: none; background: transparent; }}
{select('QComboBox::down-arrow')} {{ image: url("{chevron}"); width: 9px; height: 6px; }}
{select('QComboBox QAbstractItemView')} {{
 background: {CONTROL_SURFACE}; color: #e4e5eb; border: 1px solid {SETTINGS_BORDER_HOVER};
 selection-background-color: #3b5675; selection-color: #f4f6fb; outline: 0;
}}
{select('QComboBox QAbstractItemView::item')} {{ border: none; outline: none; }}
{select('QComboBox QAbstractItemView::item:selected')} {{ border: none; outline: none; }}
{select('QComboBox QAbstractItemView::item:hover')} {{ background: #2d4059; border: none; outline: none; }}
{select('QListWidget')} {{ border-color: {SETTINGS_LINE}; outline: 0; padding: 4px; }}
{select('QListWidget:focus')} {{ border-color: {SETTINGS_LINE}; }}
{select('QListWidget::item')} {{ padding: 7px 8px; border: 1px solid transparent; border-radius: 4px; }}
{select('QListWidget::item:hover')} {{ background: #2d4059; }}
{select('QListWidget::item:selected', 'QListWidget::item:selected:!active')} {{
 background: #3b5675; color: #f4f6fb; border: 1px solid {SETTINGS_LINE};
}}
{select('QMenu')} {{ background: {CONTROL_SURFACE}; color: #e4e5eb; border: 1px solid {SETTINGS_BORDER}; padding: 5px; }}
{select('QMenu::item')} {{ padding: 8px 16px; }}
{select('QMenu::item:selected')} {{ background: #3b5675; }}
{select('QRadioButton', 'QCheckBox')} {{ spacing: 8px; outline: none; }}
{select('QRadioButton::indicator', 'QCheckBox::indicator')} {{
 width: 16px; height: 16px; border: 1px solid {SETTINGS_BORDER_HOVER}; background: {CONTROL_SURFACE};
}}
{select('QRadioButton::indicator')} {{ border-radius: 9px; }}
{select('QCheckBox::indicator')} {{ border-radius: 3px; }}
{select('QRadioButton::indicator:hover', 'QRadioButton::indicator:focus', 'QCheckBox::indicator:hover', 'QCheckBox::indicator:focus')} {{ border-color: {SETTINGS_BORDER_FOCUS}; }}
{select('QRadioButton::indicator:checked')} {{ background: #e4e5eb; border-color: {SETTINGS_BORDER_HOVER}; }}
{select('QCheckBox::indicator:checked')} {{ background: {SETTINGS_BORDER_HOVER}; image: url("{check}"); }}
{select('QRadioButton::indicator:disabled', 'QCheckBox::indicator:disabled')} {{ border-color: #3d3d3d; }}
{select('QTabBar::tab')} {{ outline: none; }}
"""
