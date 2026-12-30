"""Nicht blockierende Verbindung zum C++/MLX-Prozess."""
from __future__ import annotations

import codecs
import json
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, Signal


class BackendClient(QObject):
    ready = Signal(dict)
    token = Signal(str, str)
    done = Signal(str, dict)
    failed = Signal(str, str, bool)

    def __init__(self, executable: Path, model: Path, tokenizer: Path, parent=None):
        super().__init__(parent)
        self.executable, self.model, self.tokenizer = map(Path, (executable, model, tokenizer))
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.readyReadStandardError.connect(self.read_error)
        self.process.errorOccurred.connect(self.process_error)
        self.process.finished.connect(self.finished)
        self.buffer = bytearray()
        self.stderr = ""
        self.decoders = {}
        self.closing = False
        self.fatal_seen = False

    def start(self):
        self.buffer.clear()
        self.stderr = ""
        self.fatal_seen = False
        self.closing = False
        self.decoders.clear()
        self.process.setProgram(str(self.executable))
        self.process.setArguments([str(self.model), str(self.tokenizer)])
        self.process.setWorkingDirectory(str(self.model.parent.parent))
        self.process.start()

    def generate(self, request_id: str, prompt: str, tokens: int = 150, temperature: float = .7):
        self.decoders[request_id] = codecs.getincrementaldecoder("utf-8")("replace")
        command = f"GEN {request_id} {tokens} {temperature} {prompt.encode('utf-8').hex()}\n"
        self.process.write(command.encode("ascii"))

    def cancel(self, request_id: str):
        self.process.write(f"CANCEL {request_id}\n".encode("ascii"))

    def read_output(self):
        self.buffer.extend(bytes(self.process.readAllStandardOutput()))
        while b"\n" in self.buffer:
            line, _, rest = self.buffer.partition(b"\n")
            self.buffer = bytearray(rest)
            if not line.strip():
                continue
            try:
                self.handle(json.loads(line))
            except (ValueError, KeyError, TypeError) as error:
                self.fatal_seen = True
                self.failed.emit("", f"Die Modellverbindung lieferte eine unlesbare Antwort: {error}", True)

    def handle(self, event):
        kind, request_id = event.get("type"), event.get("id", "")
        if kind == "ready":
            self.ready.emit(event)
        elif kind == "token":
            decoder = self.decoders.get(request_id)
            if decoder is not None:
                text = decoder.decode(bytes.fromhex(event["bytes_hex"]), final=False)
                if text:
                    self.token.emit(request_id, text)
        elif kind == "done":
            decoder = self.decoders.pop(request_id, None)
            # Stopping may leave the last UTF-8 character incomplete. Discard its
            # unfinished bytes instead of inserting a replacement character.
            if decoder is not None:
                pending, _ = decoder.getstate()
                decoder.setstate((b"", 0))
                if not pending:
                    tail = decoder.decode(b"", final=True)
                    if tail:
                        self.token.emit(request_id, tail)
            self.done.emit(request_id, event)
        elif kind == "error":
            self.decoders.pop(request_id, None)
            fatal = bool(event.get("fatal"))
            self.fatal_seen |= fatal
            text = bytes.fromhex(event["message_hex"]).decode("utf-8", errors="replace")
            self.failed.emit(request_id, text, fatal)

    def read_error(self):
        self.stderr = (self.stderr + bytes(self.process.readAllStandardError()).decode("utf-8", "replace"))[-8000:]

    def process_error(self, error):
        if not self.closing and error == QProcess.ProcessError.FailedToStart:
            self.fatal_seen = True
            self.failed.emit("", "Der Modellprozess konnte nicht gestartet werden. Bitte die App erneut einrichten.", True)

    def finished(self, code, status):
        self.read_output()
        if not self.closing and not self.fatal_seen:
            self.failed.emit("", "Die Verbindung zum Modell wurde beendet. Du kannst sie erneut starten.", True)

    def close(self):
        self.closing = True
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.write(b"QUIT\n")
            self.process.waitForBytesWritten(100)
            self.process.closeWriteChannel()
            if not self.process.waitForFinished(1800):
                self.process.terminate()
                if not self.process.waitForFinished(800):
                    self.process.kill()
                    self.process.waitForFinished(800)


class ImageBackendClient(BackendClient):
    def __init__(self, executable: Path, model: Path, tokenizer: Path, encoder: Path, parent=None):
        super().__init__(executable,model,tokenizer,parent)
        self.encoder = Path(encoder)

    def start(self):
        self.buffer.clear()
        self.stderr = ""
        self.fatal_seen = False
        self.closing = False
        self.decoders.clear()
        self.process.setProgram(str(self.executable))
        self.process.setArguments([str(self.model),str(self.tokenizer),str(self.encoder)])
        self.process.setWorkingDirectory(str(self.model.parent))
        self.process.start()

    def generate_image(self, request_id, image, question, tokens=150, temperature=.4):
        self.decoders[request_id] = codecs.getincrementaldecoder("utf-8")("replace")
        path = str(image).encode("utf-8").hex()
        command = f"GEN {request_id} {tokens} {temperature} {path} {question.encode('utf-8').hex()}\n"
        self.process.write(command.encode("ascii"))
