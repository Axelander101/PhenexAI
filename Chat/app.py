"""Phenex: Python-Desktopoberflaeche, Generierung im separaten C++-Prozess."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import uuid

from PySide6.QtCore import QSize, QTimer, Qt, Signal, QProcess
from PySide6.QtGui import QAction, QColor, QFont, QKeySequence, QPalette
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QGraphicsDropShadowEffect, QMainWindow, QMessageBox, QPushButton, QScrollArea, QSizePolicy,
    QTextEdit, QVBoxLayout, QWidget,
)

from backend import BackendClient, ImageBackendClient
from storage import ChatStore, make_prompt
from training import TrainingManager, TrainingDialog
from theme import apply_theme, is_dark, line_icon, placeholder_icon


class MessageInput(QTextEdit):
    submitted = Signal()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.submitted.emit()
            event.accept()
        else:
            super().keyPressEvent(event)


class MessageView(QFrame):
    def __init__(self, message, parent=None):
        super().__init__(parent)
        self.message = message
        user = message["role"] == "user"
        self.setObjectName("userBubble" if user else "assistantBubble")
        self.setMaximumWidth(620 if user else 780)
        if user:
            self.setMinimumHeight(52)
            self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Minimum)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(19 if user else 0, 13 if user else 8, 19 if user else 0, 14)
        layout.setSpacing(8)
        if not user:
            author = QLabel("Phenex")
            author.setObjectName("author")
            layout.addWidget(author)
        if message.get("image"):
            image_name = QLabel("Bild: " + Path(message["image"]).name)
            image_name.setTextFormat(Qt.TextFormat.PlainText)
            image_name.setToolTip(message["image"])
            image_name.setObjectName("messageStatus")
            image_name.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
            layout.addWidget(image_name)
        self.text = QLabel()
        self.text.setObjectName("messageText")
        self.text.setTextFormat(Qt.TextFormat.PlainText)
        self.text.setWordWrap(True)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.text.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        layout.addWidget(self.text)
        if not user:
            footer = QHBoxLayout()
            self.copy = QPushButton("Kopieren")
            self.copy.setObjectName("copyAnswer")
            self.copy.setAccessibleName("Antwort kopieren")
            self.copy.clicked.connect(self.copy_text)
            self.copy_timer = QTimer(self)
            self.copy_timer.setSingleShot(True)
            self.copy_timer.timeout.connect(lambda: self.copy.setText("Kopieren"))
            self.status = QLabel()
            self.status.setObjectName("messageStatus")
            footer.addWidget(self.copy)
            footer.addWidget(self.status)
            footer.addStretch()
            layout.addLayout(footer)
        self.update_message()

    def sizeHint(self):
        if self.message["role"] == "user":
            self.text.ensurePolished()
            lines = self.message["content"].splitlines() or [""]
            natural = max(self.text.fontMetrics().horizontalAdvance(line) for line in lines) + 38
            width = min(620, max(100, natural))
            height = self.layout().totalHeightForWidth(width)
            return QSize(width, max(52, height))
        return super().sizeHint()

    def update_message(self):
        self.text.setText(self.message["content"] or "…")
        if self.message["role"] == "assistant":
            self.copy.setEnabled(bool(self.message["content"]))
            self.status.setText({"generating": "Schreibt …", "cancelled": "Gestoppt",
                                 "interrupted": "Unterbrochen", "error": "Unterbrochen"}.get(self.message.get("status"), ""))

    def copy_text(self):
        QApplication.clipboard().setText(self.message["content"])
        self.copy.setText("Kopiert")
        self.copy_timer.start(1300)


class ChatWindow(QMainWindow):
    def __init__(self, store: ChatStore, backend, appearance=None):
        super().__init__()
        self.store, self.backend = store, backend
        self.appearance = appearance
        self.ready = False
        self.image_ready = False
        self.image_backend = None
        self.selected_image = None
        self.pending = None
        self.active_chat = ""
        self.message_views = {}
        self.shutting_down = False
        self.training_manager = TrainingManager(Path(__file__).resolve().parents[1], self.store.directory, self)
        self.training_dialog = None
        self.setWindowTitle("Phenex")
        self.setWindowIcon(placeholder_icon())
        self.resize(1280, 850)
        self.setMinimumSize(680, 540)
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.timeout.connect(self.save_now)
        self.make_ui()
        self.backend.ready.connect(self.on_ready)
        self.backend.token.connect(self.on_token)
        self.backend.done.connect(self.on_done)
        self.backend.failed.connect(self.on_error)
        QApplication.instance().styleHints().colorSchemeChanged.connect(self.theme_changed)
        self.theme_changed()
        if not self.store.chats:
            self.store.new_chat()
        self.select_chat(self.store.chats[0]["id"])
        self.refresh_chats()
        new_action = QAction("Neuer Chat", self)
        new_action.setShortcut(QKeySequence("Ctrl+N"))
        new_action.triggered.connect(self.new_chat)
        self.addAction(new_action)
        quit_action = QAction("Beenden", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        self.addAction(quit_action)
        sidebar_action = QAction("Seitenleiste einblenden", self)
        sidebar_action.setShortcut(QKeySequence("Ctrl+B"))
        sidebar_action.triggered.connect(self.toggle_sidebar)
        self.addAction(sidebar_action)

    def make_ui(self):
        root = QWidget()
        root.setObjectName("appShell")
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.setCentralWidget(root)
        self.sidebar = QFrame()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(248)
        side = QVBoxLayout(self.sidebar)
        side.setContentsMargins(16, 27, 16, 22)
        side.setSpacing(15)
        brand = QHBoxLayout()
        mark = QLabel()
        mark.setPixmap(placeholder_icon().pixmap(34, 34))
        mark.setObjectName("brandIcon")
        mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mark.setFixedSize(34, 34)
        name = QLabel("Phenex")
        name.setObjectName("brand")
        brand.addWidget(mark)
        brand.addWidget(name)
        brand.addStretch()
        side.addLayout(brand)
        self.new_button = QPushButton("Neuer Chat")
        self.new_button.setObjectName("newChat")
        self.new_button.clicked.connect(self.new_chat)
        side.addWidget(self.new_button)
        label = QLabel("CHATS")
        label.setObjectName("sectionLabel")
        side.addWidget(label)
        self.chat_list = QListWidget()
        self.chat_list.setAccessibleName("Gespeicherte Chats")
        self.chat_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.chat_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.chat_list.currentItemChanged.connect(self.chat_selected)
        side.addWidget(self.chat_list, 1)
        self.training_button = QPushButton("Hintergrundtraining")
        self.training_button.setObjectName("newChat")
        self.training_button.clicked.connect(self.show_training)
        side.addWidget(self.training_button)
        local = QLabel("Lokal auf deinem Mac")
        local.setObjectName("localLabel")
        side.addWidget(local)
        outer.addWidget(self.sidebar)
        pane = QWidget()
        pane.setObjectName("mainPane")
        pane.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        main = QVBoxLayout(pane)
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(0)
        header = QFrame()
        header.setObjectName("header")
        top = QHBoxLayout(header)
        top.setContentsMargins(22, 17, 26, 17)
        toggle = QPushButton()
        self.sidebar_toggle = toggle
        toggle.setAccessibleName("Seitenleiste ein- oder ausblenden")
        toggle.setFixedSize(36, 34)
        toggle.clicked.connect(self.toggle_sidebar)
        self.title = QLabel("Neuer Chat")
        self.title.setObjectName("chatTitle")
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.status_label = QLabel("Modell wird geladen …")
        self.status_label.setObjectName("statusLabel")
        top.addWidget(toggle)
        top.addWidget(self.title, 1)
        top.addWidget(self.status_label)
        main.addWidget(header)
        self.error_banner = QFrame()
        self.error_banner.setObjectName("errorBanner")
        errors = QHBoxLayout(self.error_banner)
        errors.setContentsMargins(16, 10, 12, 10)
        self.error_label = QLabel()
        self.error_label.setTextFormat(Qt.TextFormat.PlainText)
        self.error_label.setWordWrap(True)
        self.retry_button = QPushButton("Erneut versuchen")
        self.retry_button.clicked.connect(self.retry)
        errors.addWidget(self.error_label, 1)
        errors.addWidget(self.retry_button)
        self.error_banner.hide()
        main.addWidget(self.error_banner)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.host = QWidget()
        self.host.setObjectName("messageHost")
        centered = QHBoxLayout(self.host)
        centered.setContentsMargins(30, 30, 30, 24)
        centered.addStretch()
        self.column = QWidget()
        self.column.setMaximumWidth(780)
        self.messages_layout = QVBoxLayout(self.column)
        self.messages_layout.setContentsMargins(0, 0, 0, 0)
        self.messages_layout.setSpacing(25)
        centered.addWidget(self.column, 1)
        centered.addStretch()
        self.scroll.setWidget(self.host)
        main.addWidget(self.scroll, 1)
        bottom = QWidget()
        bottom_layout = QHBoxLayout(bottom)
        bottom_layout.setContentsMargins(28, 12, 28, 18)
        bottom_layout.addStretch()
        holder = QWidget()
        holder.setMaximumWidth(850)
        holder_layout = QVBoxLayout(holder)
        holder_layout.setContentsMargins(0, 0, 0, 0)
        holder_layout.setSpacing(9)
        composer = QFrame()
        composer.setObjectName("composer")
        self.composer_shadow = QGraphicsDropShadowEffect(composer)
        self.composer_shadow.setBlurRadius(28)
        self.composer_shadow.setOffset(0, 3)
        composer.setGraphicsEffect(self.composer_shadow)
        compose = QHBoxLayout(composer)
        compose.setContentsMargins(19, 15, 14, 14)
        compose.setSpacing(12)
        self.input = MessageInput()
        self.input.setObjectName("input")
        self.input.setPlaceholderText("Nachricht an Phenex")
        self.input.setAccessibleName("Deine Nachricht")
        self.input.setAcceptRichText(False)
        self.input.setTabChangesFocus(True)
        self.input.setMinimumHeight(68)
        self.input.setMaximumHeight(110)
        self.input.submitted.connect(self.send)
        self.input.textChanged.connect(self.update_controls)
        self.send_button = QPushButton("↑")
        self.send_button.setObjectName("send")
        self.send_button.setFixedSize(40, 40)
        self.send_button.clicked.connect(self.send_or_stop)
        self.image_button = QPushButton("＋")
        self.image_button.setFixedSize(34,34)
        self.image_button.setAccessibleName("Bild anhängen")
        self.image_button.setToolTip("Bild anhängen")
        self.image_button.clicked.connect(self.attach_image)
        compose.addWidget(self.image_button,0,Qt.AlignmentFlag.AlignBottom)
        compose.addWidget(self.input, 1)
        compose.addWidget(self.send_button, 0, Qt.AlignmentFlag.AlignBottom)
        self.attachment = QFrame()
        self.attachment.setObjectName("userBubble")
        self.attachment.setMinimumHeight(48)
        attachment_layout = QHBoxLayout(self.attachment)
        attachment_layout.setContentsMargins(14,5,8,5)
        self.attachment_label = QLabel()
        self.attachment_label.setTextFormat(Qt.TextFormat.PlainText)
        self.attachment_label.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        self.remove_image = QPushButton("×")
        self.remove_image.setFixedSize(30,30)
        self.remove_image.setAccessibleName("Bild entfernen")
        self.remove_image.clicked.connect(self.clear_image)
        attachment_layout.addWidget(self.attachment_label,1)
        attachment_layout.addWidget(self.remove_image)
        self.attachment.hide()
        holder_layout.addWidget(self.attachment)
        holder_layout.addWidget(composer)
        hint = QLabel("Enter zum Senden · ⇧ Enter für eine neue Zeile")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        holder_layout.addWidget(hint)
        bottom_layout.addWidget(holder, 1)
        bottom_layout.addStretch()
        main.addWidget(bottom)
        outer.addWidget(pane, 1)
        self.update_controls()

    def show_training(self):
        if self.training_dialog is None:
            root = Path(__file__).resolve().parents[1]
            self.training_dialog = TrainingDialog(
                self.training_manager,
                getattr(self.backend, "model", root / "Weights/phenex_Vaocab8192_optimized.safetensors"),
                getattr(self.backend, "tokenizer", root / "Tokenizers/phenex_bpe8192.txt"), self)
        self.training_dialog.show()
        self.training_dialog.raise_()
        self.training_dialog.activateWindow()

    def set_training_chat_busy(self, busy):
        try:
            self.training_manager.chat_busy(busy)
        except OSError:
            self.show_error("Das Hintergrundtraining konnte nicht für die Chatantwort pausiert werden.", False)

    def active_backend(self):
        return self.image_backend if self.pending and self.pending.get("image") else self.backend

    def attach_image(self):
        path, _ = QFileDialog.getOpenFileName(self,"Bild auswählen",str(Path.home()),
            "Bilder (*.png *.jpg *.jpeg *.heic *.heif *.webp *.bmp *.tif *.tiff *.gif)")
        if not path:
            return
        self.selected_image = Path(path).resolve()
        self.store.get(self.active_chat)["image"] = str(self.selected_image)
        self.update_attachment()
        self.ensure_image_backend()
        self.schedule_save()

    def clear_image(self):
        self.selected_image = None
        self.store.get(self.active_chat).pop("image",None)
        if self.image_backend and not self.pending:
            self.image_backend.close()
            self.image_ready = False
        self.set_training_chat_busy(False)
        self.update_attachment()
        self.status_label.setText("Bereit · Lokal" if self.ready else "Modell wird geladen …")
        self.schedule_save()

    def update_attachment(self):
        self.attachment.setVisible(self.selected_image is not None)
        self.attachment_label.setText("Bild: " + self.selected_image.name if self.selected_image else "")
        self.attachment_label.setToolTip(str(self.selected_image) if self.selected_image else "")
        self.update_controls()

    def ensure_image_backend(self):
        root = Path(__file__).resolve().parents[1]
        folder = root/"Weights/Multimodal/phenex-images/latest"
        encoder = root/"Weights/Vision/clip-vit-base-patch32/vision.safetensors"
        try:
            settings = json.loads(self.training_manager.settings_path.read_text())
            if settings.get("kind") == "images":
                folder = Path(settings["output"])/"latest"
                encoder = Path(settings.get("encoder",encoder))
        except (OSError,ValueError,KeyError):
            pass
        if not (folder/"model.json").is_file():
            self.show_error("Für Bilder muss zuerst der Projector mit Bild-Text-Paaren trainiert werden. "
                            "Öffne Hintergrundtraining und wähle Bilder + Text.",True)
            return False
        if self.image_backend is None or self.image_backend.model != folder or self.image_backend.encoder != encoder:
            if self.image_backend:
                self.image_backend.close()
            self.image_ready = False
            self.image_backend = ImageBackendClient(root/"build-main-gpu/Release/phenex_vision_backend",folder,
                getattr(self.backend,"tokenizer",root/"Tokenizers/phenex_bpe8192.txt"),encoder,self)
            self.image_backend.ready.connect(self.on_image_ready)
            self.image_backend.token.connect(self.on_token)
            self.image_backend.done.connect(self.on_done)
            self.image_backend.failed.connect(self.on_image_error)
        if self.image_ready:
            return True
        self.status_label.setText("Bildmodell wird geladen …")
        self.set_training_chat_busy(True)
        if self.image_backend.process.state() == QProcess.ProcessState.NotRunning:
            self.image_backend.start()
        return True

    def on_image_ready(self, metadata):
        self.image_ready = True
        if not self.pending:
            self.set_training_chat_busy(False)
        if self.selected_image:
            self.error_banner.hide()
            self.status_label.setText("Bereit · Bild + Text")
        self.update_controls()

    def on_image_error(self, request_id, text, fatal):
        if fatal:
            self.image_ready = False
        if not self.pending or self.pending.get("image"):
            self.on_error(request_id,text,False)
        self.show_error(text,fatal and self.selected_image is not None)
        if self.selected_image and not self.image_ready:
            self.status_label.setText("Bildmodell nicht bereit")
        self.update_controls()

    def theme_changed(self, *_):
        app = QApplication.instance()
        dark = is_dark(app, self.appearance)
        apply_theme(app, dark)
        self.composer_shadow.setColor(QColor(0, 0, 0, 55 if dark else 17))
        color = app.palette().color(QPalette.ColorRole.WindowText).name()
        self.sidebar_toggle.setIcon(line_icon("sidebar", color))
        self.sidebar_toggle.setIconSize(QSize(21, 21))
        self.new_button.setIcon(line_icon("compose", color))
        self.new_button.setIconSize(QSize(20, 20))
        for view in self.message_views.values():
            if view.message["role"] == "assistant":
                view.copy.setIcon(line_icon("copy", color, 15))
        self.update_controls()

    def toggle_sidebar(self):
        self.sidebar.setVisible(not self.sidebar.isVisible())

    def refresh_chats(self):
        self.chat_list.blockSignals(True)
        self.chat_list.clear()
        for chat in self.store.chats:
            item = QListWidgetItem(chat["title"])
            item.setData(Qt.ItemDataRole.UserRole, chat["id"])
            item.setSizeHint(QSize(0, 46))
            item.setToolTip(chat["title"])
            self.chat_list.addItem(item)
            if chat["id"] == self.active_chat:
                self.chat_list.setCurrentItem(item)
        self.chat_list.blockSignals(False)

    def chat_selected(self, item, _previous):
        if item:
            self.select_chat(item.data(Qt.ItemDataRole.UserRole))

    def select_chat(self, chat_id):
        self.active_chat = chat_id
        chat = self.store.get(chat_id)
        image = chat.get("image")
        self.selected_image = Path(image) if image and Path(image).is_file() else None
        self.update_attachment()
        if self.selected_image:
            self.ensure_image_backend()
        self.title.setText(chat["title"])
        self.title.setToolTip(chat["title"])
        while self.messages_layout.count():
            item = self.messages_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.message_views.clear()
        if not chat["messages"]:
            welcome = QWidget()
            layout = QVBoxLayout(welcome)
            layout.setContentsMargins(10, 100, 10, 30)
            layout.setSpacing(13)
            title = QLabel("Was möchtest du wissen?")
            title.setObjectName("welcomeTitle")
            title.setWordWrap(True)
            title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            subtitle = QLabel("Schreib eine Nachricht, um zu beginnen.")
            subtitle.setObjectName("welcomeSubtitle")
            subtitle.setWordWrap(True)
            subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(title)
            layout.addWidget(subtitle)
            self.messages_layout.addWidget(welcome)
        else:
            for message in chat["messages"]:
                row = QWidget()
                layout = QHBoxLayout(row)
                layout.setContentsMargins(0, 0, 0, 0)
                view = MessageView(message)
                if message["role"] == "user":
                    layout.addStretch(1)
                    layout.addWidget(view, 0)
                else:
                    layout.addWidget(view, 1)
                self.message_views[message["id"]] = view
                self.messages_layout.addWidget(row)
        self.messages_layout.addStretch(1)
        QTimer.singleShot(0, self.scroll_to_bottom)
        self.input.setFocus()
        self.theme_changed()

    def new_chat(self):
        if self.pending:
            self.active_backend().cancel(self.pending["request"])
        chat = self.store.new_chat()
        self.select_chat(chat["id"])
        self.refresh_chats()
        self.schedule_save()

    def on_ready(self, metadata):
        self.ready = True
        self.error_banner.hide()
        self.status_label.setText("Bereit · Bild + Text" if self.selected_image and self.image_ready else
                                  ("Bildmodell wird geladen …" if self.selected_image else "Bereit · Lokal"))
        self.status_label.setToolTip("Die Textgenerierung läuft auf deinem Mac.")
        self.update_controls()

    def send_or_stop(self):
        if self.pending:
            self.active_backend().cancel(self.pending["request"])
            self.status_label.setText("Wird gestoppt …")
        else:
            self.send()

    def send(self):
        text = self.input.toPlainText().strip()
        active_ready = self.image_ready if self.selected_image else self.ready
        if not active_ready or self.pending or not text:
            return
        if len(text) > 12000:
            self.show_error("Die Nachricht ist zu lang. Bitte kürze sie etwas.", False)
            return
        self.error_banner.hide()
        chat = self.store.get(self.active_chat)
        message = self.store.add(chat["id"], "user", text)
        if self.selected_image:
            message["image"] = str(self.selected_image)
        prompt = make_prompt(chat["messages"])
        answer = self.store.add(chat["id"], "assistant", "", "generating")
        self.pending = {"request": uuid.uuid4().hex, "chat": chat["id"], "message": answer["id"], "image":bool(self.selected_image)}
        self.input.clear()
        self.select_chat(chat["id"])
        self.refresh_chats()
        self.status_label.setText("Phenex schreibt …")
        self.update_controls()
        self.schedule_save()
        self.set_training_chat_busy(True)
        if self.selected_image:
            self.image_backend.generate_image(self.pending["request"],self.selected_image,text)
        else:
            self.backend.generate(self.pending["request"], prompt)

    def pending_message(self):
        if not self.pending:
            return None
        chat = self.store.get(self.pending["chat"])
        return next(m for m in chat["messages"] if m["id"] == self.pending["message"])

    def on_token(self, request_id, text):
        if not self.pending or request_id != self.pending["request"]:
            return
        message = self.pending_message()
        message["content"] += text
        view = self.message_views.get(message["id"])
        if view:
            near_bottom = self.scroll.verticalScrollBar().value() >= self.scroll.verticalScrollBar().maximum() - 100
            view.update_message()
            if near_bottom:
                QTimer.singleShot(0, self.scroll_to_bottom)
        self.schedule_save()

    def on_done(self, request_id, event):
        if not self.pending or request_id != self.pending["request"]:
            return
        message = self.pending_message()
        message["status"] = "cancelled" if event.get("cancelled") else "complete"
        view = self.message_views.get(message["id"])
        if view:
            view.update_message()
        self.pending = None
        self.set_training_chat_busy(False)
        self.status_label.setText("Bereit · Bild + Text" if self.selected_image and self.image_ready else ("Bereit · Lokal" if self.ready else "Nicht verbunden"))
        self.update_controls()
        self.save_now()

    def on_error(self, request_id, text, fatal):
        self.set_training_chat_busy(False)
        if self.pending and (not request_id or self.pending["request"] == request_id):
            message = self.pending_message()
            message["status"] = "error"
            view = self.message_views.get(message["id"])
            if view:
                view.update_message()
            self.pending = None
            self.save_now()
        if fatal:
            self.ready = False
            self.status_label.setText("Nicht verbunden")
        else:
            self.status_label.setText("Bereit · Lokal")
        self.show_error(text, fatal)
        self.update_controls()

    def show_error(self, text, retry):
        self.error_label.setText(text)
        self.retry_button.setVisible(retry)
        self.error_banner.show()

    def retry(self):
        if self.selected_image:
            if self.image_backend:
                self.image_backend.close()
            self.image_ready = False
            self.error_banner.hide()
            self.ensure_image_backend()
            self.update_controls()
            return
        self.backend.close()
        self.ready = False
        self.status_label.setText("Modell wird geladen …")
        self.error_banner.hide()
        self.update_controls()
        self.backend.start()

    def update_controls(self):
        busy = bool(self.pending)
        self.send_button.setText("")
        self.send_button.setIcon(line_icon("stop" if busy else "send", "#ffffff", 25))
        self.send_button.setIconSize(QSize(25, 25))
        self.send_button.setAccessibleName("Generierung stoppen" if busy else "Nachricht senden")
        self.send_button.setToolTip("Generierung stoppen" if busy else "Nachricht senden")
        active_ready = self.image_ready if self.selected_image else self.ready
        self.send_button.setEnabled(busy or (active_ready and bool(self.input.toPlainText().strip())))
        self.image_button.setEnabled(not busy)
        self.remove_image.setEnabled(not busy)

    def scroll_to_bottom(self):
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def schedule_save(self):
        if not self.save_timer.isActive():
            self.save_timer.start(500)

    def save_now(self):
        self.save_timer.stop()
        try:
            self.store.save()
        except OSError:
            self.show_error("Der Chatverlauf konnte gerade nicht gespeichert werden.", False)

    def closeEvent(self, event):
        self.shutting_down = True
        if self.pending:
            self.active_backend().cancel(self.pending["request"])
            self.pending_message()["status"] = "interrupted"
        self.backend.close()
        if self.image_backend:
            self.image_backend.close()
        self.set_training_chat_busy(False)
        self.save_now()
        event.accept()


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Phenex Desktop")
    parser.add_argument("--backend", type=Path, default=root / "build-main-gpu/Release/phenex_chat_backend")
    parser.add_argument("--model", type=Path, default=root / "Weights/phenex_Vaocab8192_optimized.safetensors")
    parser.add_argument("--tokenizer", type=Path, default=root / "Tokenizers/phenex_bpe8192.txt")
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "Library/Application Support/Phenex")
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Phenex")
    app.setOrganizationName("Phenex")
    app.setStyle("Fusion")
    app.setFont(QFont(".AppleSystemUIFont", 13))
    app.setWindowIcon(placeholder_icon())
    try:
        store = ChatStore(args.data_dir)
    except ValueError as error:
        QMessageBox.critical(None, "Chatverlauf konnte nicht geladen werden", str(error))
        return 1
    backend = BackendClient(args.backend.resolve(), args.model.resolve(), args.tokenizer.resolve())
    window = ChatWindow(store, backend)
    window.show()
    QTimer.singleShot(0, backend.start)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
