# Phenex

Ein eigenes Sprachmodell mit lokalem GPU-Training und einer Desktop-Chat-App für macOS.

Die Oberfläche entsteht mit Python und PySide6. C++ und MLX übernehmen Modellberechnungen auf der Apple-GPU.

> README-Prototyp: Offene Angaben sind mit **ERGÄNZEN** markiert. Entwicklungsprojekt; die Antwortqualität hängt vom trainierten Modell ab.

**Desktop-App · C++/MLX · Python/PySide6 · Apple Silicon**

> **ERGÄNZEN – Vorschau:** Einen zugeschnittenen Screenshot mit Beispieldaten unter `docs/images/phenex-chat.png` ablegen. Optional eine kurze Demo „Frage senden → Antwort stoppen“. Der Phoenix ist bis dahin ein Platzhalter-Icon.

[Starten](#schnellstart) · [Training](#training) · [Projektstruktur](#projektstruktur) · [Grenzen](#aktueller-stand-und-grenzen)

## Was kann Phenex?

- Texte lokal erzeugen und Antworten stückweise anzeigen.
- Chats speichern, neue Chats anlegen und Antworten kopieren.
- GPU-Training pausieren, speichern und später fortsetzen.
- Sprach- und Programmierdaten aus getrennten Dateien mischen.
- Bildverarbeitung über einen vortrainierten Encoder und einen trainierbaren Projector einbinden.

## Voraussetzungen

| Bestandteil | Voraussetzung |
| --- | --- |
| Hardware | Apple-Silicon-Mac; bisher auf einem M4 verwendet |
| Build | Xcode mit Command Line Tools und CMake ab 3.25 |
| Sprache | C++20 und Python 3 mit `venv`/`pip` |
| Oberfläche | PySide6-Essentials; Version in `Chat/requirements.txt` |
| Modell | Passender Phenex-Checkpoint und der dazugehörige Tokenizer |
| Getestete Umgebung | **ERGÄNZEN:** macOS-, Xcode-, CMake- und Python-Versionen |

Die aktuelle Buildkonfiguration verwendet ein macOS-Deployment-Target von 27.2. Eine niedrigere Mindestversion ist noch nicht dokumentiert oder geprüft. RAM- und Speicherbedarf hängen von Modell und Daten ab.

## Schnellstart

Alle Befehle in dieser Dokumentation werden im Projekt-Hauptordner ausgeführt.

1. Repository herunterladen oder klonen. **ERGÄNZEN:** Repository-URL und gewünschter Branch.
2. Prüfen, dass `External/mlx` vorhanden ist. Projektgewichte und Tokenizer separat bereitstellen.
3. Desktop-App einrichten:

```bash
python3 Chat/setup_desktop.py
```

Das Skript erstellt eine Python-Umgebung, installiert die UI-Abhängigkeiten, baut die C++-Backends und erzeugt die lokale App samt Desktop-Verknüpfung. Es lädt keine Phenex-Modellgewichte herunter.

4. **Phenex** auf dem Desktop öffnen. Auf „Bereit · Lokal“ warten und eine Eingabe senden.

**Erwartetes Ergebnis:** Die Eingabe erscheint im Chat; generierte Antwortteile werden ergänzt. Das ist eine Funktionsprüfung, kein Beleg für richtige Antworten.

## Training

In der App **Hintergrundtraining** öffnen und Quellmodell, Tokenizer, Trainingsdateien und einen eigenen Ausgabeordner wählen.

| Ziel | Daten und Vorgehen |
| --- | --- |
| Sprachmodell weitertrainieren | `Data/training.txt` und `Data/validation.txt` |
| Programmierwissen ergänzen | Datenmix mit `Data/Programming/`; Startwert 30 % Programmieren |
| Frage-Antwort-Muster üben | `Data/Instruction/`; Grenzen des aktuellen Texttrainers beachten |
| Bilder einbinden | Bild-Text-Paare und trainierten Projector verwenden |

Der Texttrainer verarbeitet zufällige Tokenfenster und berechnet den Fehler auf allen Ziel-Tokens. Gezieltes Instruction-Tuning mit Dialoggrenzen und Fehler nur auf Antworten ist noch offen.

Ein neuer Ausgabeordner beginnt einen neuen Datenlauf mit den gewählten Gewichten. Ein vorhandener eigener Fortsetzungsstand setzt diesen Lauf fort. Quellen und Tokenizer müssen dazu passen.

Mehr dazu: [Training](Train/README.md), [Daten](Data/README.md), [Modellstände](Weights/README.md).

## Projektstruktur

```text
PhenexAi/
├── Chat/          Python-App und C++-Backends
├── Train/         Modellbausteine, Training und Tests
├── Data/          Sprach-, Programmier- und Frage-Antwort-Daten
├── Tokenizers/    Gespeicherte Tokenizer
├── Weights/       Modellstände und Optimizer-Zustände
├── Scripts/       Build- und Datenhilfen
├── External/      Externe Bibliotheken
├── CMakeLists.txt
└── README.md
```

## Tests

Nach dem Build lassen sich unter anderem diese Prüfungen starten:

```bash
Chat/.venv/bin/python Chat/test_desktop.py
Chat/.venv/bin/python Chat/test_training.py
build-main-gpu/Release/gpu_checks
build-main-gpu/Release/mixed_training_checks
```

Die GPU-Prüfprogramme müssen vorher gebaut werden; Details stehen in der Trainingsvorlage. Tests arbeiten mit kleinen Testfällen und ersetzen keine Bewertung eines fertig trainierten Modells.

## Aktueller Stand und Grenzen

- Sprachmodell und Chatoberfläche sind vorhanden; korrektes Antworten ist keine garantierte Eigenschaft der Oberfläche.
- Programmierdaten richten keine automatische Codeausführung ein.
- Ein Bild-Encoder allein macht das Sprachmodell noch nicht zum Bildassistenten.
- Hintergrundaktivität ist ein Zeitbudget. Der Wärmeschutz nutzt macOS-Wärmezustände, keine Grad-Celsius-Messung.
- Die gebündelte App verwendet Dateien im lokalen Projektordner und ist noch keine eigenständig verteilbare Anwendung.

## Mitwirken und Planung

**ERGÄNZEN:** gewünschter Entwicklungsbranch, Regeln für Änderungen, Issue-Kontakt und geplante nächste Schritte. Keine Trainingsdaten, Tokenizer oder Gewichte ungeprüft in Code-Commits aufnehmen.

## Lizenz und Quellen

**ERGÄNZEN:** Lizenz und Urheberangabe für den eigenen Phenex-Code. Eine Projektlizenz ist noch nicht festgelegt; diese Vorlage erteilt keine Lizenz.

Externe Bibliotheken, Datensätze und Encodergewichte haben eigene Lizenzbedingungen. Herkunft und Nachweise stehen bei den jeweiligen Komponenten. Die Apache-2.0-Lizenz der Programmierdaten gilt nicht automatisch für das gesamte Projekt.

## Weiterführende Anleitungen

- [Gemischtes Sprach- und Programmiertraining](../../Train/MIXED_TRAINING.md)
- [Hintergrundbetrieb und Wärmesteuerung](../../Chat/BACKGROUND_TRAINING.md)
- [Bild-Text-Verarbeitung](../../Train/VISION.md)
- [Quellen des Sprachkorpus](../../Data/SOURCES.md)
