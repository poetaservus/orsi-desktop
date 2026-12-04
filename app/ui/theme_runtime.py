"""Resolve cosmetic theme values for existing Qt widgets without rebuilding UI."""
from __future__ import annotations

import base64
import re

from PySide6.QtCore import QByteArray, QBuffer, QIODevice, QObject, QRectF, QSize, QSizeF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QImageReader, QLinearGradient, QPainter, QPixmap, QPalette
from PySide6.QtWidgets import QDialog, QWidget

from app.ui.themes import ASSETS, ICON_FILES, ORIGINAL, ThemeError, ThemeRepository
from app.ui.settings_style import settings_typography
from app.settings.font import FontSettings
from app.ui.fonts import load_font


# Legacy style literals define the Original palette. Their semantic aliases
# let a partial custom palette replace only the requested colors.
_GROUPS = {
    "text": "#dce2ee #e4e5eb #d9dde5 #eeeeef #ededee #ededed #d9dce3 #d6d9e0 #e4e6eb #d5d6dc #ccd3de #cbd0da #e2e5eb #e7ebf1 #dddddf",
    "text_muted": "#b1b8c8 #939cac #b5bccb #a6aebe #bec4d0 #b9bfcc #c6c9d2 #929292 #c7cad2 #b9c2d0 #bcc7d5 #aeb8c8 #a7adb7 #acb2c0 #b8becc #b6b9c0 #9baec6",
    "text_disabled": "#777d8b #777777 #a2afc1 #545964 #777c83 #777c8b",
    "surface": "#243247 #292d36 #303640 #262626 #202328 #343f50 #202224 #151719 #252627 #20242d #292d3c #323747 #262a33",
    "surface_hover": "#2d4059 #3e4551 #454852 #414753 #42484d #41485b #292a30",
    "surface_pressed": "#1c2a3f #2c2e35 #1e1f24",
    "settings_bottom": "#090c15",
    "border": "#40536d #35465e #4b505d #3c3c3c #424242 #48525f #526171 #35393f #3b4046 #666666 #373c43 #505050 #686868 #3d3d3d #d6d6d62a",
    "focus": "#91bfe0 #6983a2 #91baff #65bdea #80adf8 #c4e3f6 #888888",
    "selection": "#3b5675 #355e7e #3b3b3b #2475ef",
    "selection_text": "#f4f6fb #ffffff",
    "scrollbar": "#657385 #3f4149",
    "error": "#f2a5a5 #e6b1b1 #f4b8b8 #efb4b4",
    "success": "#8fcaac",
}
STYLE_ROLES = {value: role for role, values in _GROUPS.items() for value in values.split()}
_COLORS = re.compile(r"#[0-9a-fA-F]{8}\b|#[0-9a-fA-F]{6}\b|rgba\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\)")
_BORDERLESS_CONTROLS = re.compile(
    r"\b(?:QPushButton|QComboBox|QMenu|QLineEdit|QSpinBox|QDoubleSpinBox|QTextEdit|QPlainTextEdit)\b")
_SETTINGS_CONTROLS = re.compile(
    r"\b(?:QPushButton|QComboBox|QMenu|QLineEdit|QSpinBox|QDoubleSpinBox|QTextEdit|QPlainTextEdit|QListWidget)\b")


def color(value):
    """Manifest colors use conventional RGBA, while QColor hex uses ARGB."""
    if isinstance(value, QColor):
        return QColor(value)
    if isinstance(value, str) and value.startswith("#") and len(value) == 9:
        return QColor(int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16), int(value[7:9], 16))
    return QColor(value)


def _key(value):
    value = color(value)
    rgb = value.name().lower()
    return rgb if value.alpha() == 255 else rgb + f"{value.alpha():02x}"


def _css(value):
    value = color(value)
    if value.alpha() == 255:
        return value.name()
    return f"rgba({value.red()}, {value.green()}, {value.blue()}, {value.alpha()})"


def controller_for(widget):
    while widget is not None:
        controller = getattr(widget, "theme_controller", None)
        if controller is not None:
            return controller
        widget = widget.parentWidget()
    return None


def theme_color(widget, original, role=None):
    controller = controller_for(widget)
    original = color(original)
    role = role or STYLE_ROLES.get(_key(original))
    return color(controller.current.palette.get(role, original)) if controller else original


def theme_code_font(widget):
    controller = controller_for(widget)
    return controller.current.font_roles.get("code", {}) if controller else {}


def themed_stylesheet(widget, source):
    source = settings_typography(widget, source)
    controller = controller_for(widget)
    palette = controller.current.palette if controller else {}

    def control_borders(match):
        selectors, rules = match.group(1), match.group(2)
        choices = selectors.split(",")
        borderless = [selector for selector in choices if _BORDERLESS_CONTROLS.search(selector)
                      and (getattr(widget, "_theme_focus_border_role", "focus")
                           if ":focus" in selector else "border") not in palette]
        # Keep the border's space so removing Original's outline cannot change
        # control geometry. Explicit theme borders still take effect.
        transparent = re.sub(r"\bborder(?:-[\w-]+)?\s*:[^;{}]+;",
                             lambda item: _COLORS.sub("transparent", item.group()), rules)
        if not borderless or transparent == rules:
            return match.group(0)
        others = [selector for selector in choices if selector not in borderless]
        unchanged = ",".join(others) + "{" + rules + "}" if others else ""
        return unchanged + ",".join(borderless) + "{" + transparent + "}"

    source = re.sub(r"([^{}]+)\{([^{}]*)\}", control_borders, source)
    if controller is None:
        return source
    theme = controller.current
    family = controller.family
    if "dialog_surface" in theme.palette:
        source = re.sub(r'image:\s*url\("[^"\n]*/(?:settings_chevron|chevron-up).svg"\);', 'image: none;', source)
        check = (ASSETS / "themes" / "an-idea" / "icons" / "control-check.svg").as_posix()
        source = re.sub(r'image:\s*url\("[^"\n]*/assets/check.svg"\);', f'image: url("{check}");', source)
    source = source.replace("font-family: Saira", f'font-family: "{family}"') if family != "Saira" else source
    fonts = theme.font_roles
    if theme.weight is not None:
        source = re.sub(r"font-weight:\s*(\d+)", lambda m:
                        "font-weight: " + str(theme.weight if int(m[1]) <= 400 else 500), source)
    if "code" in fonts:
        source = re.sub(r"font-family:\s*Consolas[^;]*;",
                        f'font-family: "{fonts["code"]["family"]}", Consolas, monospace; font-weight: {fonts["code"]["weight"]};', source)
    if "greeting" in fonts:
        def greeting(match):
            rules = re.sub(r"font-family:[^;]*;", f'font-family: "{fonts["greeting"]["family"]}";', match[2])
            rules = re.sub(r"font-weight:[^;]*;", f'font-weight: {fonts["greeting"]["weight"]};', rules)
            return match[1] + "{" + rules + "}"
        source = re.sub(r"(QLabel#startupGreeting\s*)\{([^{}]*)\}", greeting, source)
    if not theme.palette:
        return source

    parent = widget
    in_settings = False
    in_dialog = False
    while parent is not None:
        if isinstance(parent, QDialog) or parent.objectName() == "profileLoginPanel":
            in_dialog = True
        if parent.objectName() == "settingsPanel":
            in_settings = True
        parent = parent.parentWidget()

    def block(match):
        selectors, rules = match.group(1), match.group(2)
        choices = selectors.split(",")
        if ("dialog_surface" in theme.palette and any("QDialog" in choice for choice in choices)
                and any("QDialog" not in choice for choice in choices)):
            # Shared profile rules address both the light page and dark dialogs.
            # Resolve their surfaces separately instead of darkening the whole group.
            return "".join(block(re.match(r"([^{}]+)\{([^{}]*)\}", selector + "{" + rules + "}"))
                           for selector in choices)
        # Code keeps its established syntax palette and monospace typography.
        is_code = any(name in selectors for name in ("#codeBlock", "#codeEditor", "#codeHeader", "#codeLanguage"))
        if is_code:
            if "code_surface" not in theme.palette:
                return match.group(0)
            if "," in selectors:
                return "".join(block(re.match(r"([^{}]+)\{([^{}]*)\}", selector + "{" + rules + "}"))
                               for selector in selectors.split(","))
        dark = "dialog_surface" in theme.palette and (in_dialog or "QDialog" in selectors or "#profileLoginPanel" in selectors)

        def declaration(item):
            prop, value = item.group(1), item.group(2)

            def replace(token):
                raw = token.group()
                if raw.startswith("rgba"):
                    rgba = [int(v) for v in re.findall(r"\d+", raw)]
                    original = QColor(*rgba)
                else:
                    original = color(raw)
                role = STYLE_ROLES.get(_key(original))
                if prop.startswith("background"):
                    role = (getattr(widget, "_theme_selection_background_role", "selection")
                            if "selected" in selectors or "selection" in prop else
                            "surface_pressed" if ":pressed" in selectors else
                            "surface_hover" if ":hover" in selectors else role or "surface")
                elif "border" in prop:
                    role = getattr(widget, "_theme_focus_border_role", "focus") if ":focus" in selectors else "border"
                elif prop == "color":
                    role = ("user_text" if "#userMessage" in selectors else
                            "composer_text" if "#messageInput" in selectors else
                            "text_disabled" if ":disabled" in selectors else
                            getattr(widget, "_theme_text_role", None) or role or "text")
                    if in_settings or "#settingsPanel" in selectors or "#settingsPage" in selectors:
                        if role in {"text", "text_muted"} and "settings_text" in theme.palette:
                            role = "settings_text"
                        if (":disabled" not in selectors and _SETTINGS_CONTROLS.search(selectors)
                                and "#settingsNavigation" not in selectors and "#settingsClose" not in selectors
                                and "settings_control_text" in theme.palette):
                            role = "settings_control_text"
                elif prop == "selection-background-color":
                    role = "selection"
                elif prop == "selection-color":
                    role = "selection_text"
                if "code_surface" in theme.palette and "#errorMessage" in selectors and prop == "color":
                    role = "error"
                if is_code:
                    if prop == "color":
                        role = "code_text"
                    elif prop.startswith("background") and "selection" not in prop and "QScrollBar" not in selectors:
                        role = "code_surface"
                if dark:
                    if role in {"error", "success"} and prop == "color":
                        return raw  # Keep the existing readable semantic ink on charcoal.
                    if prop == "color" and role not in {"error", "success", "text_disabled"}:
                        role = "dialog_muted" if role == "text_muted" else "dialog_text"
                    elif prop.startswith("background") and "selection" not in prop:
                        role = "dialog_input" if _SETTINGS_CONTROLS.search(selectors) else "dialog_surface"
                if any(name in selectors for name in ("#loginPrimary", "#profileChoicePrimary")) and "action_text" in theme.palette:
                    if prop == "color":
                        role = "action_text"
                    elif prop.startswith("background"):
                        role = "accent"
                if "#settingsNavigationHighlight" in selectors and prop.startswith("background"):
                    role = "settings_active_background" if "settings_active_background" in theme.palette else role
                if "action_text" in theme.palette and "QTabBar::tab:selected" in selectors and "border" in prop:
                    role = "accent"
                if "action_text" in theme.palette and ":checked" in selectors and "::indicator" in selectors:
                    if prop.startswith("background"):
                        role = "accent"
                    elif "border" in prop:
                        role = "focus"
                return _css(theme.palette[role]) if role in theme.palette else raw

            return prop + ":" + _COLORS.sub(replace, value) + ";"

        rules = re.sub(r"([\w-]+)\s*:([^;{}]+);", declaration, rules)
        return selectors + "{" + rules + "}"

    if "{" not in source:
        return re.sub(r"([^{}]+)\{([^{}]*)\}", block, "QWidget{" + source + "}")[8:-1]
    rendered = re.sub(r"([^{}]+)\{([^{}]*)\}", block, source)
    # Settings pages declare their inherited label color after their shared
    # control rules. Keep an optional value color equally specific and last.
    if widget.objectName() in {"settingsPanel", "settingsPage"} and "settings_control_text" in theme.palette:
        root = "QFrame#settingsPanel" if widget.objectName() == "settingsPanel" else "QWidget#settingsPage"
        selectors = ", ".join(f"{root} {name}:enabled" for name in
            ("QPushButton", "QComboBox", "QLineEdit", "QSpinBox", "QDoubleSpinBox",
             "QTextEdit", "QPlainTextEdit", "QListWidget"))
        rendered += selectors + " { color: " + _css(theme.palette["settings_control_text"]) + "; }"
    if widget.objectName() == "settingsPanel":
        for role, state in (("settings_text", ""), ("settings_active_text", ":checked")):
            if role in theme.palette:
                rendered += (f"QFrame#settingsPanel QPushButton#settingsNavigation{state} {{ color: "
                             + _css(theme.palette[role]) + "; }")
    if widget.objectName() == "personalProfilePage" and "settings_control_text" in theme.palette and not in_dialog:
        rendered += ("QWidget#personalProfilePage QPushButton:enabled { color: "
                     + _css(theme.palette["settings_control_text"]) + "; }")
    if widget.objectName() == "personalProfilePage" and "profile_container_background" in theme.palette:
        rendered += ("QWidget#personalProfilePage QFrame#profileCard, "
                     "QWidget#personalProfilePage QListWidget { background: "
                     + _css(theme.palette["profile_container_background"]) + "; }")
    if widget.objectName() == "questionComposer":
        inputs = [f"QFrame#questionComposer {name}" for name in ("QPlainTextEdit", "QLineEdit", "QComboBox")]
        for role, prop, selectors in (
                ("question_input_background", "background", inputs + ["QFrame#questionComposer QComboBox QAbstractItemView"]),
                ("question_input_border", "border-color", inputs),
                ("question_input_focus", "border-color", [item + ":focus" for item in inputs])):
            if role in theme.palette:
                rendered += ", ".join(selectors) + " { " + prop + ": " + _css(theme.palette[role]) + "; }"
    if "dialog_surface" in theme.palette:
        if widget.objectName() == "mainWindow":
            rendered += (f'QToolTip {{ background: {_css(palette["surface"])}; color: {_css(palette["text"])}; '
                         f'border: 1px solid {_css(palette["border"])}; font-family: "{family}"; }}')
            rendered += (f'QDialog {{ background: {_css(palette["dialog_surface"])}; color: {_css(palette["dialog_text"])}; }}'
                         f'QDialog QLabel {{ color: {_css(palette["dialog_text"])}; }}'
                         'QDialog QLineEdit, QDialog QComboBox, QDialog QPlainTextEdit, QDialog QTextEdit, QDialog QPushButton '
                         f'{{ background: {_css(palette["dialog_input"])}; color: {_css(palette["dialog_text"])}; }}')
            rendered += ('QDialog QLineEdit, QDialog QComboBox '
                         f'{{ border: 1px solid {_css(palette["border"])}; }}'
                         'QDialog QLineEdit:focus, QDialog QComboBox:focus, QDialog QPushButton:focus '
                         f'{{ border-color: {_css(palette["accent"])}; }}'
                         'QComboBox::down-arrow { image: none; }')
            rendered += ('QCheckBox::indicator, QRadioButton::indicator '
                         f'{{ background: {_css(palette["surface"])}; border: 1px solid {_css(palette["border"])}; }}'
                         'QCheckBox::indicator { border-radius: 3px; } QRadioButton::indicator { border-radius: 7px; }'
                         'QCheckBox::indicator:checked, QRadioButton::indicator:checked '
                         f'{{ background: {_css(palette["accent"])}; border-color: {_css(palette["focus"])}; }}'
                         f'QCheckBox::indicator:checked {{ image: url("{check}"); }}')
            if "code_text" in palette:
                rendered += (f'QFrame#codeBlock QLabel#codeLanguage {{ color: {_css(palette["code_text"])}; }}'
                             f'QFrame#codeBlock QPushButton#copyCodeButton:hover, '
                             f'QFrame#codeBlock QPushButton#copyCodeButton:focus {{ background: {_css(palette["dialog_input"])}; }}')
        if widget.objectName() == "personalProfilePage" and in_dialog:
            rendered += (f'QWidget#personalProfilePage QLineEdit {{ background: {_css(palette["dialog_input"])}; '
                         f'color: {_css(palette["dialog_text"])}; border-color: transparent; }}'
                         f'QWidget#personalProfilePage QLineEdit:focus {{ border-color: {_css(palette["accent"])}; }}'
                         f'QWidget#personalProfilePage QPushButton:focus {{ border-color: {_css(palette["accent"])}; }}'
                         f'QWidget#personalProfilePage QPushButton#loginMore:focus {{ color: {_css(palette["accent"])}; }}')
            if theme.identity == "an-idea":
                password = 'QWidget#personalProfilePage QLineEdit[profileUnlockControl="true"]'
                unlock = 'QWidget#personalProfilePage QPushButton#loginPrimary[profileUnlockControl="true"]'
                password_focus = _css(color(palette["dialog_input"]).lighter(115))
                unlock_focus = _css(color(palette["accent"]).lighter(115))
                rendered += (f'{password}, {unlock} {{ border: none; }}'
                             f'{password}:focus {{ background: {password_focus}; }}'
                             f'{unlock}:focus:!pressed {{ background: {unlock_focus}; }}')
    return rendered


def apply_theme_style(widget, source):
    widget._theme_style_source = source
    widget.setStyleSheet(themed_stylesheet(widget, source))


def theme_icon(widget, action):
    controller = controller_for(widget)
    if controller:
        parent = widget
        while parent is not None:
            role = ("code_text" if parent.objectName() == "codeBlock" else
                    "dialog_text" if isinstance(parent, QDialog) or parent.objectName() == "profileLoginPanel" else None)
            if role in controller.current.palette:
                return controller.current.icon(action, color_role=role)
            parent = parent.parentWidget()
        return controller.current.icon(action)
    return QIcon(str(ASSETS / ICON_FILES[action]))


def set_theme_icon(widget, action):
    widget._theme_icon_action = action
    widget.setIcon(theme_icon(widget, action))


def apply_theme_tree(root):
    controller = controller_for(root)
    if controller:
        controller.apply_tree(root)


def _image(data):
    buffer = QBuffer()
    buffer.setData(QByteArray(data))
    buffer.open(QIODevice.OpenModeFlag.ReadOnly)
    reader = QImageReader(buffer)
    size = reader.size()
    if not size.isValid() or size.width() > 8192 or size.height() > 8192 or size.width() * size.height() > 24_000_000:
        raise ThemeError("Theme images must be valid and at most 24 megapixels / 8192 pixels per side.")
    if reader.supportsAnimation():
        raise ThemeError("Theme images must be static.")
    result = reader.read()
    if result.isNull():
        raise ThemeError("Could not decode a theme image.")
    return result


def _pixmap(data):
    result = QPixmap.fromImage(_image(data))
    if result.isNull():
        raise ThemeError("Could not decode a theme image.")
    return result


class PreparedTheme:
    def __init__(self, package):
        self.package = package
        manifest = package["manifest"]
        self.identity, self.name = manifest["id"], manifest["name"]
        self.palette = manifest.get("palette", {})
        self.family = "Saira"
        self.warning = ""
        self.font_id = -1
        self.font_ids = []
        self.font_roles = {}
        self.weight = manifest.get("font", {}).get("weight")
        self.background = manifest.get("background", {})
        self.background_image = None
        self.paper_texture = None
        self.paper_atmosphere = None
        self.paper_shadow = None
        self.background_cache = None
        self._icons = {}
        self.assets = {key: base64.b64decode(value) for key, value in package["assets"].items()}
        try:
            font = manifest.get("font", {})
            self.family = self._load_font(font, "Saira")
            self.font_id = self.font_ids[0] if self.font_ids else -1
            for role in ("greeting", "code"):
                if role in font:
                    fallback = "Consolas" if role == "code" else self.family
                    self.font_roles[role] = {"family": self._load_font(font[role], fallback),
                                             "weight": font[role].get("weight", 400)}
            if self.background.get("type") == "image":
                self.background_image = _pixmap(self.assets[self.background["file"]])
                crop = self.background.get("top_crop", 0)
                if crop:
                    if crop >= self.background_image.height():
                        raise ThemeError("Background crop exceeds the image height.")
                    self.background_image = self.background_image.copy(0, crop, self.background_image.width(), self.background_image.height() - crop)
            if self.background.get("finish") == "archive-paper":
                self.paper_atmosphere = _image(self.assets[self.background["atmosphere"]])
                if "texture" in self.background:
                    self.paper_texture = _pixmap(self.assets[self.background["texture"]])
                self.paper_shadow = _pixmap(self.assets[self.background["shadow"]])
            for action in ICON_FILES:
                self.icon(action)
        except Exception:
            self.close()
            raise

    def _load_font(self, font, fallback):
        if "file" in font:
            font_id = QFontDatabase.addApplicationFontFromData(QByteArray(self.assets[font["file"]]))
            self.font_ids.append(font_id)
            families = QFontDatabase.applicationFontFamilies(font_id)
            if not families:
                raise ThemeError("Could not load the bundled font.")
            family = families[0]
            if re.search(r"[\x00-\x1f\"'{};\\]", family):
                raise ThemeError("Invalid bundled font family.")
            return family
        if "family" in font:
            installed = {name.casefold(): name for name in QFontDatabase.families()}
            if font["family"].casefold() in installed:
                return installed[font["family"].casefold()]
            self.warning = ("The requested font is unavailable. Saira is being used." if fallback == "Saira"
                            else "The requested font is unavailable. A fallback font is being used.")
        return fallback

    def icon(self, action, *, color_role="icon"):
        key = (action, color_role)
        if key in self._icons:
            return self._icons[key]
        name = self.package["manifest"].get("icons", {}).get(action)
        if name:
            data = self.assets[name]
            if name.lower().endswith(".svg"):
                from PySide6.QtSvg import QSvgRenderer
                renderer = QSvgRenderer(QByteArray(data))
                if not renderer.isValid():
                    raise ThemeError("Could not load a theme icon.")
                result = QIcon()
                for side in (16, 22, 24, 28, 32, 48, 64, 96, 128):
                    pixmap = QPixmap(side, side)
                    pixmap.fill(Qt.GlobalColor.transparent)
                    painter = QPainter(pixmap)
                    renderer.render(painter)
                    painter.end()
                    result.addPixmap(pixmap)
            else:
                result = QIcon(_pixmap(data))
        else:
            result = QIcon(str(ASSETS / ICON_FILES[action]))
            if color_role in self.palette:
                tinted = QIcon()
                for side in (16, 22, 24, 28, 32, 48, 64, 96, 128):
                    pixmap = result.pixmap(QSize(side, side))
                    painter = QPainter(pixmap)
                    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
                    painter.fillRect(pixmap.rect(), color(self.palette[color_role]))
                    painter.end()
                    tinted.addPixmap(pixmap)
                result = tinted
        self._icons[key] = result
        return result

    def close(self):
        for font_id in self.font_ids:
            if font_id >= 0:
                QFontDatabase.removeApplicationFont(font_id)
        self.font_ids.clear()
        self.font_id = -1
        self.font_roles.clear()
        self._icons.clear()
        self.assets.clear()
        self.background_image = None
        self.paper_texture = None
        self.paper_atmosphere = None
        self.paper_shadow = None
        self.background_cache = None
        self.package = {}
        self.palette = {}
        self.background = {}


def paint_theme_background(widget, painter, target, source):
    controller = controller_for(widget)
    if controller is None or not controller.current.background:
        return False
    theme = controller.current
    background = theme.background
    bounds = QRectF(widget.rect())
    scale = widget.devicePixelRatioF() if theme.paper_atmosphere is not None else 1.0
    size = widget.size() * scale
    pixels = QRectF(source.x() * scale, source.y() * scale, source.width() * scale, source.height() * scale)
    cache = theme.background_cache
    if cache is not None and cache.size() == size and cache.devicePixelRatio() == scale:
        painter.drawPixmap(target, cache, pixels)
        return True
    # Render once, then sample the same pixels for the surface and bottom glass.
    # This also avoids gradient raster rounding seams between separate regions.
    theme.background_cache = QPixmap(size)
    theme.background_cache.setDevicePixelRatio(scale)
    theme.background_cache.fill(Qt.GlobalColor.transparent)
    canvas = QPainter(theme.background_cache)
    kind = background["type"]
    if kind == "solid":
        canvas.fillRect(bounds, color(background["color"]))
        if background.get("finish") == "archive-paper":
            from app.ui.archive_paper import paint_paper
            paint_paper(canvas, bounds, theme.paper_atmosphere, theme.paper_texture)
    elif kind == "gradient":
        direction = background.get("direction", "vertical")
        end = bounds.bottomLeft() if direction == "vertical" else bounds.topRight() if direction == "horizontal" else bounds.bottomRight()
        gradient = QLinearGradient(bounds.topLeft(), end)
        colors = background["colors"]
        for index, value in enumerate(colors):
            gradient.setColorAt(index / (len(colors) - 1), color(value))
        canvas.fillRect(bounds, gradient)
    else:
        image = theme.background_image
        canvas.fillRect(bounds, theme_color(widget, "#101214", "surface"))
        fit = background.get("fit", "cover")
        destination = QRectF(bounds)
        if fit != "stretch":
            ratios = (bounds.width() / image.width(), bounds.height() / image.height())
            ratio = max(ratios) if fit == "cover" else min(ratios)
            destination.setSize(QSizeF(image.size()) * ratio)
            destination.moveCenter(bounds.center())
        canvas.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        canvas.drawPixmap(destination, image, QRectF(image.rect()))
    canvas.end()
    painter.drawPixmap(target, theme.background_cache, pixels)
    return True


def paint_composer_shadow(widget, painter, rect):
    controller = controller_for(widget)
    if controller and controller.current.paper_shadow is not None:
        from app.ui.archive_paper import paint_shadow
        paint_shadow(painter, rect, controller.current.paper_shadow)


class ThemeController(QObject):
    changed = Signal()

    def __init__(self, window, preferences):
        super().__init__(window)
        self.window = window
        self.repository = ThemeRepository(preferences)
        self.current = PreparedTheme({"manifest": dict(ORIGINAL), "assets": {}})
        self.notice = self.repository.error
        self.font_settings = FontSettings.for_preferences(preferences)
        self.font_identity = self.font_settings.identity
        self._font_family = ""
        self.font_notice = ("The saved font preference is unreadable; your settings were preserved."
                            if self.font_settings.load_error else "")
        try:
            self._font_family = load_font(self.font_identity)
        except (OSError, ValueError):
            self.font_notice = "The saved font is unavailable. Theme default is active; your selection is preserved."
        self._applying = False
        self._original_font_weight = window.font().weight()
        self._original_palette = QPalette(window.palette())
        self._native_palette_active = False
        selected = self.repository.selected()
        if isinstance(selected, str) and selected != "original":
            try:
                self.current = PreparedTheme(self.repository.packages[selected])
                self.notice = self.current.warning or self.notice
            except Exception:
                self.notice = "The saved theme is unavailable. Original is active; your selection is preserved."

    @property
    def family(self):
        return self._font_family or self.current.family

    def apply_tree(self, root):
        if self._applying:
            return
        self._applying = True
        try:
            widgets = (root, *root.findChildren(QWidget))
            editorial = self.current.weight is not None
            # Native response widgets may set a font before receiving a parent.
            # Remember explicit fonts and restore inheritance when leaving an
            # opt-in typography theme, rather than making that choice permanent.
            for widget in widgets:
                saved = getattr(widget, "_theme_original_font", None)
                if editorial and saved is None:
                    widget._theme_original_font = (widget.font(), widget.testAttribute(Qt.WidgetAttribute.WA_SetFont))
                elif not editorial and saved is not None:
                    widget.setFont(saved[0] if saved[1] else QFont())
                    del widget._theme_original_font
            root_font = self.window.font()
            root_font.setFamily(self.family)
            root_font.setWeight(QFont.Weight(self.current.weight or self._original_font_weight))
            if self.window.font() != root_font:
                self.window.setFont(root_font)
            if "dialog_surface" in self.current.palette:
                native = QPalette(self._original_palette)
                for qt_role, role in (("WindowText", "text"), ("Text", "text"), ("ButtonText", "text"),
                                      ("Window", "settings_top"), ("Base", "surface"), ("Button", "surface"),
                                      ("AlternateBase", "surface_hover"), ("Highlight", "selection"),
                                      ("HighlightedText", "selection_text"), ("PlaceholderText", "placeholder"),
                                      ("Link", "text"), ("LinkVisited", "text")):
                    native.setColor(getattr(QPalette.ColorRole, qt_role), color(self.current.palette[role]))
                if self.window.palette() != native:
                    self.window.setPalette(native)
                self._native_palette_active = True
            elif self._native_palette_active:
                self.window.setPalette(self._original_palette)
                self._native_palette_active = False
            for widget in widgets:
                if editorial:
                    role = ("greeting" if widget.objectName() == "startupGreeting" else
                            "code" if widget.objectName() in {"codeEditor", "approvalPath", "approvalContent", "approvalDetails"} else "")
                    typography = self.current.font_roles.get(role, {})
                    font = widget.font()
                    font.setFamily(typography.get("family", self.family))
                    font.setWeight(QFont.Weight(typography.get("weight",
                        self.current.weight if font.weight() <= 400 else 500)))
                    if widget.font() != font:
                        widget.setFont(font)
                source = getattr(widget, "_theme_style_source", None)
                if source is not None:
                    rendered = themed_stylesheet(widget, source)
                    if widget.styleSheet() != rendered:
                        widget.setStyleSheet(rendered)
                action = getattr(widget, "_theme_icon_action", None)
                if action:
                    widget.setIcon(self.current.icon(action))
                if hasattr(widget, "refresh_theme_icons"):
                    widget.refresh_theme_icons()
                if widget.objectName() == "codeEditor":
                    layout = getattr(widget, "_theme_original_code_layout", None)
                    if "code" in self.current.font_roles:
                        if layout is None:
                            widget._theme_original_code_layout = (widget.minimumHeight(), widget.maximumHeight(), widget.tabStopDistance())
                        metrics = widget.fontMetrics()
                        lines = max(2, min(14, widget.toPlainText().count("\n") + 1))
                        widget.setFixedHeight(max(76, min(320, max(metrics.height(), metrics.lineSpacing()) * lines + 36)))
                        widget.setTabStopDistance(metrics.horizontalAdvance(" ") * 4)
                    elif layout is not None:
                        widget.setMinimumHeight(layout[0])
                        widget.setMaximumHeight(layout[1])
                        widget.setTabStopDistance(layout[2])
                        del widget._theme_original_code_layout
                    block = widget.parentWidget()
                    if hasattr(block, "highlighter"):
                        block.highlighter.set_maximum_weight(500 if "code" in self.current.font_roles else None)
                # Explicit composer/greeting fonts must follow the stylesheet family.
                if widget.objectName() in {"messageInput", "startupGreeting"}:
                    font = widget.font()
                    greeting = self.current.font_roles.get("greeting", {}) if widget.objectName() == "startupGreeting" else {}
                    font.setFamily(greeting.get("family", self.family))
                    widget.setFont(font)
                if widget.objectName() == "messageInput":
                    palette = widget.palette()
                    palette.setColor(QPalette.ColorRole.PlaceholderText, theme_color(widget, "#a2a8ba", "placeholder"))
                    widget.setPalette(palette)
                if widget.inherits("QLineEdit") and ("dialog_muted" in self.current.palette
                        or getattr(widget, "_theme_placeholder_overridden", False)):
                    parent = widget.parentWidget()
                    while parent is not None and parent.objectName() != "profileLoginPanel" and not isinstance(parent, QDialog):
                        parent = parent.parentWidget()
                    if parent is not None:
                        palette = widget.palette()
                        palette.setColor(QPalette.ColorRole.PlaceholderText,
                            color(self.current.palette["dialog_muted"]) if "dialog_muted" in self.current.palette
                            else self._original_palette.color(QPalette.ColorRole.PlaceholderText))
                        widget.setPalette(palette)
                        widget._theme_placeholder_overridden = "dialog_muted" in self.current.palette
                widget.update()
        finally:
            self._applying = False

    def select(self, identity, *, persist=True):
        if identity not in self.repository.packages:
            raise ThemeError("This theme is unavailable.")
        prepared = PreparedTheme(self.repository.packages[identity])
        try:
            if persist:
                self.repository.save_selection(identity)
        except Exception:
            prepared.close()
            raise
        previous, self.current = self.current, prepared
        self._refresh_appearance()
        previous.close()
        self.notice = prepared.warning
        controls = self.window.settings_panel.theme_controls
        controls.refresh()
        controls.status.setText(self.notice)
        self.changed.emit()

    def _refresh_appearance(self):
        self.apply_tree(self.window)
        self.window.chat.refresh_theme()
        self.window.bottom_glass._transition_blur = None
        self.window.bottom_glass.update()

    def select_font(self, identity, *, persist=True):
        family = load_font(identity)
        if persist:
            self.font_settings.select(identity)
        self.font_identity, self._font_family = identity, family
        self.font_notice = ""
        self._refresh_appearance()
        self.changed.emit()

    def clear(self):
        previous = self.current
        self.current = PreparedTheme({"manifest": dict(ORIGINAL), "assets": {}})
        self.font_settings.close()
        self.font_identity, self._font_family, self.font_notice = "theme", "", ""
        self.apply_tree(self.window)
        previous.close()
        self.repository.clear()

    def release(self):
        self.font_settings.close()
        self.current.close()
        self.repository.clear()
