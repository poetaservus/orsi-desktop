"""Desktop Qt components."""

import os
import sys
from pathlib import Path


if sys.platform == "win32":
    # Qt loads multimedia plugins lazily, after PySide's import-time DLL setup.
    _qt_package = Path(sys.prefix) / "Lib" / "site-packages" / "PySide6"
    if _qt_package.is_dir():
        _qt_dll_directory = os.add_dll_directory(str(_qt_package))
