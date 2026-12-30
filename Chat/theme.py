"""Farben und austauschbares Platzhalter-Icon."""
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPalette, QPen, QPixmap


def is_dark(app, override=None):
    if override:
        return override == "dark"
    scheme = app.styleHints().colorScheme()
    if scheme == Qt.ColorScheme.Unknown:
        return app.palette().color(QPalette.ColorRole.Window).lightness() < 128
    return scheme == Qt.ColorScheme.Dark


def placeholder_icon():
    custom = Path(__file__).resolve().parent / "assets/icon.png"
    if custom.is_file():
        return QIcon(str(custom))
    image = QPixmap(128, 128)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#3269d6"))
    painter.drawRoundedRect(4, 4, 120, 120, 30, 30)
    font = QFont("Helvetica Neue", 68)
    font.setWeight(QFont.Weight.DemiBold)
    painter.setFont(font)
    painter.setPen(QColor("#ffffff"))
    painter.drawText(image.rect(), Qt.AlignmentFlag.AlignCenter, "P")
    painter.end()
    return QIcon(image)


def line_icon(name, color, size=20):
    """Consistent rounded strokes instead of font-dependent symbol glyphs."""
    image = QPixmap(size * 2, size * 2)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size * 2 / 24, size * 2 / 24)
    pen = QPen(QColor(color), 1.65)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    if name == "sidebar":
        painter.drawRoundedRect(3, 4, 18, 16, 3, 3)
        painter.drawLine(9, 4, 9, 20)
    elif name == "compose":
        painter.drawRoundedRect(4, 5, 14, 15, 3, 3)
        painter.setBrush(QColor(color))
        painter.drawLine(10, 14, 20, 4)
        painter.drawLine(17, 4, 20, 7)
    elif name == "copy":
        painter.drawRoundedRect(8, 8, 12, 12, 2, 2)
        painter.drawLine(4, 15, 4, 5)
        painter.drawLine(4, 5, 14, 5)
    elif name == "stop":
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color))
        painter.drawRoundedRect(7, 7, 10, 10, 2, 2)
    elif name == "send":
        painter.drawLine(12, 18, 12, 6)
        painter.drawLine(6, 12, 12, 6)
        painter.drawLine(12, 6, 18, 12)
    painter.end()
    image.setDevicePixelRatio(2)
    return QIcon(image)


def apply_theme(app, dark):
    c = {
        "bg": "#18191d" if dark else "#ffffff",
        "side": "#111216" if dark else "#fafafa",
        "text": "#edf0f5" if dark else "#20242c",
        "muted": "#a4aab7" if dark else "#69717e",
        "line": "#30323a" if dark else "#e9ebef",
        "hover": "#252730" if dark else "#e9ecf2",
        "selection": "#25334f" if dark else "#e5edfc",
        "bubble": "#25354f" if dark else "#eaf3ff",
        "composer": "#22242b" if dark else "#ffffff",
        "disabled": "#555c6a" if dark else "#b3bbca",
        "error_bg": "#38252a" if dark else "#fff0f1",
        "error": "#ffb4bd" if dark else "#922b3b",
    }
    palette = QPalette()
    for role, value in [(QPalette.ColorRole.Window, c["bg"]),
                        (QPalette.ColorRole.WindowText, c["text"]),
                        (QPalette.ColorRole.Base, c["bg"]),
                        (QPalette.ColorRole.Text, c["text"]),
                        (QPalette.ColorRole.Button, c["side"]),
                        (QPalette.ColorRole.ButtonText, c["text"]),
                        (QPalette.ColorRole.Highlight, "#3269d6"),
                        (QPalette.ColorRole.HighlightedText, "#ffffff")]:
        palette.setColor(role, QColor(value))
    app.setPalette(palette)
    app.setStyleSheet(f"""
        QWidget {{ color: {c['text']}; font-family: '.AppleSystemUIFont', 'Helvetica Neue', sans-serif; font-size: 16px; }}
        QWidget#mainPane, QWidget#messageHost, QScrollArea, QScrollArea > QWidget > QWidget {{ background: {c['bg']}; }}
        QMainWindow, QWidget#appShell {{ background: {c['side']}; }}
        QWidget#mainPane {{ border-top-left-radius: 25px; border-left: 1px solid {c['line']}; }}
        QFrame#sidebar {{ background: {c['side']}; border: none; }}
        QLabel {{ background: transparent; }}
        QLabel#brand {{ font-size: 23px; font-weight: 600; }}
        QLabel#brandIcon {{ color: #ffffff; background: transparent; border-radius: 10px; font-size: 18px; font-weight: 600; }}
        QLabel#sectionLabel {{ color: {c['muted']}; font-size: 11px; font-weight: 600; }}
        QLabel#localLabel, QLabel#statusLabel, QLabel#hint, QLabel#messageStatus {{ color: {c['muted']}; font-size: 12px; }}
        QLabel#chatTitle {{ font-size: 16px; font-weight: 500; }}
        QLabel#welcomeTitle {{ font-size: 32px; font-weight: 600; }}
        QLabel#welcomeSubtitle {{ color: {c['muted']}; font-size: 14px; }}
        QLabel#author {{ color: {c['muted']}; font-size: 12px; font-weight: 500; }}
        QLabel#messageText {{ font-size: 17px; }}
        QFrame#userBubble {{ background: {c['bubble']}; border-radius: 24px; }}
        QFrame#assistantBubble {{ background: transparent; }}
        QFrame#header {{ border: none; border-top-left-radius: 25px; background: {c['bg']}; }}
        QFrame#composer {{ background: {c['composer']}; border: 1px solid {c['line']}; border-radius: 28px; }}
        QTextEdit#input {{ border: none; background: transparent; padding: 3px; font-size: 17px; selection-background-color: #3269d6; }}
        QListWidget {{ border: none; background: transparent; outline: none; }}
        QListWidget::item {{ padding: 13px 12px; margin: 3px 0; border-radius: 14px; font-size: 15px; }}
        QListWidget::item:hover {{ background: {c['hover']}; }}
        QListWidget::item:selected {{ background: {c['selection']}; color: {c['text']}; }}
        QPushButton {{ border: none; border-radius: 12px; background: transparent; padding: 8px 11px; }}
        QPushButton:hover {{ background: {c['hover']}; }}
        QPushButton:focus {{ border: 1px solid #3269d6; }}
        QPushButton#newChat {{ background: transparent; border: none; text-align: left; padding: 12px 10px; font-size: 16px; }}
        QPushButton#newChat:hover {{ background: {c['hover']}; }}
        QPushButton#copyAnswer {{ font-size: 12px; color: {c['muted']}; padding: 3px 5px; }}
        QPushButton#send {{ background: #3269d6; color: #ffffff; border-radius: 20px; padding: 0; font-size: 24px; font-weight: 500; }}
        QPushButton#send:hover {{ background: #2459be; }}
        QPushButton#send:disabled {{ background: {c['disabled']}; color: #ffffff; }}
        QFrame#errorBanner {{ background: {c['error_bg']}; border-radius: 9px; }}
        QFrame#errorBanner QLabel {{ color: {c['error']}; font-size: 12px; }}
        QScrollBar:vertical {{ border: none; background: transparent; width: 9px; margin: 2px; }}
        QScrollBar::handle:vertical {{ background: {c['line']}; border-radius: 3px; min-height: 28px; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
    """)
