"""Live-Steuerung des getrennten C++-GPU-Trainingsprozesses."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from PySide6.QtCore import QObject, QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QSlider, QSpinBox, QVBoxLayout, QWidget, QScrollArea, QFrame,
)


def atomic_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(handle, "w") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class TrainingManager(QObject):
    changed = Signal(dict)

    def __init__(self, root: Path, directory: Path, parent=None):
        super().__init__(parent)
        self.root, self.directory = root, directory
        self.control = directory / "training.control"
        self.status = directory / "training.status.json"
        self.settings_path = directory / "training.settings.json"
        self.log = directory / "training.log"
        self.process = None
        self.settings = dict(mode="auto", activity=100, paused=0, stop=0, only_ac=1, chat_busy=0)
        try:
            for line in self.control.read_text().splitlines():
                key, value = line.split("=", 1)
                if key in self.settings:
                    self.settings[key] = value if key == "mode" else int(value)
        except (OSError, ValueError):
            pass
        if self.settings["mode"] not in ("auto", "full", "background"):
            self.settings["mode"] = "auto"
        self.settings["activity"] = max(10, min(100, self.settings["activity"]))
        self.settings["chat_busy"] = 0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(1000)
        self.last = {}

    def running(self):
        if self.process is not None and self.process.poll() is None:
            return True
        lock = Path(str(self.control) + ".lock")
        if not lock.exists():
            return False
        with lock.open("r+") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(stream, fcntl.LOCK_UN)
                return False
            except BlockingIOError:
                return True

    def write(self, **changes):
        self.settings.update(changes)
        text = "version=1\n" + "".join(f"{key}={value}\n" for key, value in self.settings.items())
        atomic_text(self.control, text)
        self.refresh()

    def chat_busy(self, busy):
        # Kein periodisches Schreiben, nur beim Beginn/Ende einer Antwort.
        if self.running():
            self.write(chat_busy=int(busy))

    def refresh(self):
        state = {}
        try:
            state = json.loads(self.status.read_text())
        except (OSError, ValueError):
            pass
        state["running"] = self.running()
        if state["running"] and "state" not in state:
            state["state"] = "loading"
        if not state["running"] and state.get("state") not in ("finished", "stopped", "error"):
            state["state"] = "inactive"
        self.last = state
        self.changed.emit(state)

    def start(self, fields):
        if self.running():
            raise RuntimeError("Das Hintergrundtraining läuft bereits.")
        image_training = fields.get("kind", "text") == "images"
        executable = self.root / ("build-main-gpu/Release/PhenexVision" if image_training else "build-main-gpu/Release/phenex_background_train")
        if not executable.is_file():
            raise RuntimeError("Trainingsprogramm fehlt. Zuerst Chat/build_backend.py ausführen.")
        for name in (("model", "tokenizer", "training", "validation", "encoder") if image_training else ("model", "tokenizer", "training", "validation")):
            if not Path(fields[name]).is_file():
                raise RuntimeError(f"Datei fehlt: {fields[name]}")
        mixed = not image_training and bool(fields.get("mix_programming", 0))
        if mixed:
            for key in ("extra_training", "extra_validation"):
                if not Path(fields.get(key, "")).is_file():
                    raise RuntimeError(f"Datei fehlt: {fields.get(key, '')}")
            percent = int(fields.get("extra_percent", 30))
            if not 1 <= percent <= 99:
                raise RuntimeError("Programmieranteil muss zwischen 1 und 99 % liegen.")
            paths = [Path(fields[key]).resolve() for key in ("training", "validation", "extra_training", "extra_validation")]
            if len(set(paths)) != 4:
                raise RuntimeError("Bitte vier getrennte Trainings- und Validierungsdateien wählen.")
        output = Path(fields["output"]).resolve()
        if output / "latest.safetensors" == Path(fields["model"]).resolve() or output / "best.safetensors" == Path(fields["model"]).resolve():
            raise RuntimeError("Bitte einen getrennten Ausgabeordner wählen.")
        self.write(stop=0, paused=0, chat_busy=0)
        atomic_text(self.settings_path, json.dumps(fields, ensure_ascii=False, indent=2))
        # Alten Status nicht als Status des neuen Laufs anzeigen.
        atomic_text(self.status, json.dumps({"state": "loading", "updated": time.time()}))
        arguments = [str(executable)]
        for key in ("model", "tokenizer", "training", "validation", "output", "epochs"):
            arguments.extend(["--" + key, str(fields[key])])
        if image_training:
            arguments.extend(["--encoder", str(fields["encoder"]), "--train-language", str(int(fields.get("train_language", 0))),
                              "--batch-size", str(fields.get("image_batch", 4))])
        if mixed:
            arguments.extend(["--extra-training", fields["extra_training"], "--extra-validation", fields["extra_validation"],
                              "--extra-percent", str(percent)])
        arguments.extend(["--control", str(self.control), "--status", str(self.status)])
        self.directory.mkdir(parents=True, exist_ok=True)
        with self.log.open("ab") as log:
            self.process = subprocess.Popen(arguments, cwd=self.root, stdin=subprocess.DEVNULL,
                                            stdout=log, stderr=log, start_new_session=True)
        self.refresh()


class TrainingDialog(QDialog):
    def __init__(self, manager: TrainingManager, model: Path, tokenizer: Path, parent=None):
        super().__init__(parent)
        self.manager = manager
        self.setWindowTitle("Phenex · Hintergrundtraining")
        self.resize(760, 760)
        self.setStyleSheet("""
            QLineEdit, QComboBox, QSpinBox { border: 1px solid palette(midlight); border-radius: 8px; padding: 6px 9px; }
            QSlider::groove:horizontal { height: 5px; background: palette(midlight); border-radius: 2px; }
            QSlider::sub-page:horizontal { background: #3269d6; border-radius: 2px; }
            QSlider::handle:horizontal { background: #3269d6; width: 18px; height: 18px; margin: -7px 0; border-radius: 9px; }
            QPushButton { border: 1px solid palette(midlight); padding: 9px 12px; border-radius: 10px; }
            QPushButton#startTraining { background: #3269d6; color: white; border: none; }
            QPushButton#startTraining:disabled { background: palette(midlight); color: palette(mid); }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 22)
        layout.setSpacing(15)
        title = QLabel("Hintergrundtraining")
        title.setStyleSheet("font-size: 23px; font-weight: 600; margin-bottom: 8px;")
        layout.addWidget(title)
        note = QLabel("Modus und Aktivität kannst du jederzeit ändern. Bei kritischer Wärme pausiert jeder Modus. "
                      "Die Prozentzahl ist ein Zeitbudget, keine reservierte GPU-Leistung.")
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        self.mode = QComboBox()
        for label, value in (("Automatisch nach Wärme", "auto"), ("Im Hintergrund", "background"), ("Über Nacht / volle Leistung", "full")):
            self.mode.addItem(label, value)
        self.mode.setCurrentIndex(max(0, self.mode.findData(manager.settings["mode"])))
        form.addRow("Modus", self.mode)
        row = QHBoxLayout()
        self.activity = QSlider(Qt.Orientation.Horizontal)
        self.activity.setRange(10, 100)
        self.activity.setSingleStep(5)
        self.activity.setValue(manager.settings["activity"])
        self.percent = QLabel()
        self.percent.setMinimumWidth(55)
        row.addWidget(self.activity, 1)
        row.addWidget(self.percent)
        form.addRow("Aktivität / Obergrenze", row)
        self.only_ac = QCheckBox("Nur am Netzteil trainieren")
        self.only_ac.setChecked(bool(manager.settings["only_ac"]))
        form.addRow("", self.only_ac)
        layout.addLayout(form)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.summary)
        self.details = QLabel()
        self.details.setWordWrap(True)
        layout.addWidget(self.details)
        paths = QFormLayout()
        self.kind = QComboBox()
        self.kind.addItem("Text", "text")
        self.kind.addItem("Bilder + Text", "images")
        paths.addRow("Trainingsart", self.kind)
        defaults = dict(kind="text",encoder=str(manager.root/"Weights/Vision/clip-vit-base-patch32/vision.safetensors"),train_language=0,image_batch=4,model=str(model), tokenizer=str(tokenizer), training=str(manager.root / "Data/training.txt"),
                        validation=str(manager.root / "Data/validation.txt"),
                        output=str(manager.root / "Weights/Background" / model.stem), epochs=0)
        defaults.update(mix_programming=0, extra_percent=30,
                        extra_training=str(manager.root / "Data/Programming/training.txt"),
                        extra_validation=str(manager.root / "Data/Programming/validation.txt"))
        try:
            defaults.update(json.loads(manager.settings_path.read_text()))
        except (OSError, ValueError):
            pass
        self.kind.setCurrentIndex(max(0,self.kind.findData(defaults.get("kind","text"))))
        self.path_rows = {}
        self.fields = {}
        self.pickers = []
        for key, label in (("model", "Quellmodell"), ("tokenizer", "Tokenizer"), ("training", "Trainingstext"),
                           ("validation", "Validierungstext"), ("extra_training", "Programmierdaten"),
                           ("extra_validation", "Programmier-Validierung"), ("encoder", "Bild-Encoder"), ("output", "Eigener Ausgabeordner")):
            edit = QLineEdit(str(defaults[key]))
            edit.setToolTip(str(defaults[key]))
            button = QPushButton("…")
            button.setFixedWidth(35)
            button.setAccessibleName(label + " auswählen")
            button.clicked.connect(lambda _, k=key: self.pick(k))
            container = QWidget()
            row = QHBoxLayout(container)
            row.setContentsMargins(0,0,0,0)
            row.addWidget(edit, 1); row.addWidget(button)
            paths.addRow(label, container)
            self.path_rows[key] = (paths.labelForField(container),container)
            self.fields[key] = edit
            self.pickers.append(button)
        self.mix_programming = QCheckBox("Sprach- und Programmierdaten mischen")
        self.mix_programming.setChecked(bool(defaults.get("mix_programming", 0)))
        paths.addRow("", self.mix_programming)
        self.extra_percent = QSpinBox()
        self.extra_percent.setRange(1, 99)
        self.extra_percent.setSuffix(" %")
        self.extra_percent.setValue(int(defaults.get("extra_percent", 30)))
        paths.addRow("Anteil Programmierdaten", self.extra_percent)
        self.extra_percent_label = paths.labelForField(self.extra_percent)
        self.epochs = QSpinBox()
        self.epochs.setRange(0, 10000)
        self.epochs.setSpecialValueText("Bis ich stoppe")
        self.epochs.setValue(int(defaults["epochs"]))
        paths.addRow("Weitere Epochen", self.epochs)
        self.train_language = QCheckBox("Phenex zusätzlich zum Projector mittrainieren")
        self.train_language.setChecked(bool(defaults.get("train_language",0)))
        paths.addRow("", self.train_language)
        self.image_batch = QSpinBox()
        self.image_batch.setRange(1,8)
        self.image_batch.setValue(int(defaults.get("image_batch",4)))
        paths.addRow("Bild-Batchgröße",self.image_batch)
        self.image_batch_label = paths.labelForField(self.image_batch)
        path_host = QWidget()
        path_host.setLayout(paths)
        path_scroll = QScrollArea()
        path_scroll.setWidgetResizable(True)
        path_scroll.setFrameShape(QFrame.Shape.NoFrame)
        path_scroll.setMinimumHeight(170)
        path_scroll.setWidget(path_host)
        layout.addWidget(path_scroll,1)
        self.files_note = QLabel("Fortsetzen: latest.safetensors + AdamW + Datenposition. Beste Validierung: best.safetensors. "
                            "Beide liegen im eigenen Ausgabeordner. Das Quellmodell bleibt erhalten.")
        self.files_note.setWordWrap(True)
        layout.addWidget(self.files_note)
        controls = QHBoxLayout()
        self.start_button = QPushButton("Starten / fortsetzen")
        self.start_button.setObjectName("startTraining")
        self.pause_button = QPushButton("Pausieren")
        self.stop_button = QPushButton("Speichern und stoppen")
        controls.addWidget(self.start_button); controls.addWidget(self.pause_button); controls.addWidget(self.stop_button)
        layout.addLayout(controls)
        footer = QLabel("Das Training läuft auch bei geschlossenem Chatfenster weiter. Im Ruhezustand des Macs ruht es. "
                        "Nach einem Neustart hier wieder fortsetzen. Wärmegrenze: macOS „kritisch“, keine °C-Messung.")
        footer.setWordWrap(True)
        footer.setStyleSheet("font-size: 12px;")
        layout.addWidget(footer)
        self.mix_programming.toggled.connect(self.mix_changed)
        self.kind.currentIndexChanged.connect(self.kind_changed)
        self.mode.currentIndexChanged.connect(self.mode_changed)
        self.activity.valueChanged.connect(self.change)
        self.only_ac.toggled.connect(self.change)
        self.start_button.clicked.connect(self.start)
        self.pause_button.clicked.connect(self.pause)
        self.stop_button.clicked.connect(lambda: self.manager.write(stop=1))
        self.manager.changed.connect(self.update_status)
        self.update_percent()
        self.update_kind()
        self.manager.refresh()

    def update_kind(self):
        images = self.kind.currentData() == "images"
        for widget in self.path_rows["encoder"]: widget.setVisible(images)
        mixed = not images and self.mix_programming.isChecked()
        self.mix_programming.setVisible(not images)
        self.extra_percent.setVisible(mixed)
        self.extra_percent_label.setVisible(mixed)
        for key in ("extra_training", "extra_validation"):
            for widget in self.path_rows[key]: widget.setVisible(mixed)
        self.train_language.setVisible(images)
        self.image_batch.setVisible(images)
        self.image_batch_label.setVisible(images)
        self.files_note.setText(
            "Fortsetzen: latest/model.json mit Sprachmodell, Projector, AdamW und Datenposition. Beste Validierung: best/model.json."
            if images else "Fortsetzen: latest.safetensors mit AdamW und Datenposition. Beste Validierung: best.safetensors.")
        self.path_rows["training"][0].setText("Bild-Text-Training (JSONL)" if images else "Trainingstext")
        self.path_rows["validation"][0].setText("Bild-Text-Validierung (JSONL)" if images else "Validierungstext")

    def mix_changed(self):
        folder = "Weights/Programming" if self.mix_programming.isChecked() else "Weights/Background"
        self.fields["output"].setText(str(self.manager.root / folder / Path(self.fields["model"].text()).stem))
        self.update_kind()

    def kind_changed(self):
        images = self.kind.currentData() == "images"
        root = self.manager.root
        self.fields["training"].setText(str(root/("Data/Images/training.jsonl" if images else "Data/training.txt")))
        self.fields["validation"].setText(str(root/("Data/Images/validation.jsonl" if images else "Data/validation.txt")))
        output = root/"Weights/Multimodal/phenex-images" if images else root/("Weights/Programming" if self.mix_programming.isChecked() else "Weights/Background")/Path(self.fields["model"].text()).stem
        self.fields["output"].setText(str(output))
        self.update_kind()

    def pick(self, key):
        if key == "output":
            value = QFileDialog.getExistingDirectory(self, "Ausgabeordner", self.fields[key].text())
        else:
            value, _ = QFileDialog.getOpenFileName(self, "Datei auswählen", self.fields[key].text())
        if value:
            self.fields[key].setText(value)

    def update_percent(self):
        full = self.mode.currentData() == "full"
        self.activity.setEnabled(not full)
        self.percent.setText("100 %" if full else f"{self.activity.value()} %")

    def mode_changed(self):
        self.activity.blockSignals(True)
        self.activity.setValue(10 if self.mode.currentData() == "background" else 100)
        self.activity.blockSignals(False)
        self.change()

    def change(self, *_):
        self.update_percent()
        try:
            self.manager.write(mode=self.mode.currentData(), activity=self.activity.value(), only_ac=int(self.only_ac.isChecked()))
        except OSError as error:
            QMessageBox.warning(self, "Einstellung konnte nicht gespeichert werden", str(error))

    def start(self):
        try:
            self.change()
            fields = {key: edit.text().strip() for key, edit in self.fields.items()}
            fields["epochs"] = self.epochs.value()
            fields.update(mix_programming=int(self.mix_programming.isChecked()), extra_percent=self.extra_percent.value(), kind=self.kind.currentData(),train_language=int(self.train_language.isChecked()),image_batch=self.image_batch.value())
            self.manager.start(fields)
        except (OSError, RuntimeError) as error:
            QMessageBox.warning(self, "Training konnte nicht starten", str(error))

    def pause(self):
        self.manager.write(paused=0 if self.manager.settings["paused"] else 1)

    def update_status(self, state):
        names = {"loading": "Modell und Daten werden vorbereitet …", "running": "Läuft", "waiting": "Läuft mit Rechenpausen",
                 "paused": "Manuell pausiert", "cooling": "Kühlt ab – automatische Schutzpause",
                 "battery": "Wartet auf das Netzteil", "chat": "Wartet, bis die Chatantwort fertig ist",
                 "control_error": "Steuerdatei ungültig – pausiert", "stopping": "Speichert und stoppt …",
                 "stopped": "Gestoppt und gespeichert", "finished": "Training beendet", "error": "Fehler", "inactive": "Nicht aktiv"}
        running = state.get("running", False)
        status = names.get(state.get("state"), "Wird gestartet …" if running else "Nicht aktiv")
        self.summary.setText(status + ("\n" + state["error"] if state.get("error") else ""))
        thermal = {"normal": "normal", "fair": "erhöht", "serious": "ernst", "critical": "kritisch", "unknown": "unbekannt"}.get(state.get("thermal"), "wird geprüft")
        phase = {"training": "Training", "validation": "Validierung", "saving": "Speichern", "loading": "Vorbereitung"}.get(state.get("phase"), "Vorbereitung")
        self.details.setText(f"{phase} · Wärme: {thermal} · Zeitbudget: {state.get('activity', 0)} %\n"
                             f"Epoche {state.get('epoch', 0)} · Fenster {state.get('examples', 0):,}/{state.get('total', 0):,} · AdamW-Schritt {state.get('steps', 0):,}")
        self.details.setToolTip(str(self.manager.log))
        self.start_button.setEnabled(not running)
        self.pause_button.setEnabled(running and not self.manager.settings["stop"])
        self.pause_button.setText("Weitertrainieren" if self.manager.settings["paused"] else "Pausieren")
        self.stop_button.setEnabled(running and not self.manager.settings["stop"])
        for edit in self.fields.values(): edit.setEnabled(not running)
        for button in self.pickers: button.setEnabled(not running)
        self.epochs.setEnabled(not running)
        self.kind.setEnabled(not running)
        self.mix_programming.setEnabled(not running)
        self.extra_percent.setEnabled(not running)
        self.train_language.setEnabled(not running)
        self.image_batch.setEnabled(not running)
