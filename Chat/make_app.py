"""Creates a local macOS app and an optional Desktop shortcut."""
from pathlib import Path
import argparse
import os
import plistlib
import shlex
import subprocess
import sys
import tempfile

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtWidgets import QApplication


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--desktop", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    app = QApplication.instance() or QApplication([])
    assets = root / "Chat/assets"
    assets.mkdir(exist_ok=True)
    icon = assets / "icon.png"
    if not icon.exists():
        image = QImage(1024, 1024, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#3269d6"))
        painter.drawRoundedRect(30, 30, 964, 964, 238, 238)
        font = QFont("Helvetica Neue", 530)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor("#ffffff"))
        painter.drawText(image.rect(), Qt.AlignmentFlag.AlignCenter, "P")
        painter.end()
        image.save(str(icon))
    bundle = root / "dist/Phenex.app"
    info = bundle / "Contents/Info.plist"
    if info.exists() and plistlib.loads(info.read_bytes()).get("CFBundleIdentifier") != "local.phenex.desktop":
        raise RuntimeError("An dieser Stelle liegt bereits eine andere App.")
    macos = bundle / "Contents/MacOS"
    resources = bundle / "Contents/Resources"
    macos.mkdir(parents=True, exist_ok=True)
    resources.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        iconset = Path(temporary) / "Phenex.iconset"
        iconset.mkdir()
        image = QImage(str(icon))
        if image.isNull():
            raise RuntimeError("Chat/assets/icon.png ist keine lesbare PNG-Datei.")
        for size in (16, 32, 128, 256, 512):
            for scale in (1, 2):
                pixels = size * scale
                suffix = "@2x" if scale == 2 else ""
                resized = image.scaled(pixels, pixels, Qt.AspectRatioMode.KeepAspectRatio,
                                       Qt.TransformationMode.FastTransformation)
                resized.save(str(iconset / f"icon_{size}x{size}{suffix}.png"))
        subprocess.run(["/usr/bin/iconutil", "-c", "icns", str(iconset), "-o", str(resources / "Phenex.icns")], check=True)
    launcher = macos / "Phenex"
    python = root / "Chat/.venv/bin/python"
    launcher.write_text(
        "#!/bin/sh\n"
        'mkdir -p "$HOME/Library/Logs/Phenex"\n'
        f"cd {shlex.quote(str(root))}\n"
        f"exec {shlex.quote(str(python))} {shlex.quote(str(root / 'Chat/app.py'))} "
        '>> "$HOME/Library/Logs/Phenex/app.log" 2>&1\n'
    )
    launcher.chmod(0o755)
    metadata = {
        "CFBundleName": "Phenex", "CFBundleDisplayName": "Phenex",
        "CFBundleIdentifier": "local.phenex.desktop", "CFBundleVersion": "1",
        "CFBundleShortVersionString": "0.1.0", "CFBundleExecutable": "Phenex",
        "CFBundlePackageType": "APPL", "CFBundleIconFile": "Phenex.icns",
        "NSHighResolutionCapable": True, "LSMinimumSystemVersion": "13.0",
    }
    info.write_bytes(plistlib.dumps(metadata))
    print("App erstellt:", bundle)
    if args.desktop:
        shortcut = Path.home() / "Desktop/Phenex.app"
        if shortcut.is_symlink() and shortcut.resolve() == bundle:
            print("Desktop-Verknuepfung bereits vorhanden.")
        elif shortcut.exists() or shortcut.is_symlink():
            print("Desktop-Verknuepfung nicht geaendert: dort liegt bereits eine Datei.")
        else:
            shortcut.symlink_to(bundle, target_is_directory=True)
            print("Desktop-Verknuepfung erstellt:", shortcut)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
