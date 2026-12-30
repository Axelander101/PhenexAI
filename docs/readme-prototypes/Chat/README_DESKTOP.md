# Phenex Desktop

Lokale Chat-App mit Python/PySide6; C++ und MLX übernehmen die Modellgenerierung.

[Projektübersicht](../README.md) · [Training](../Train/README.md)

> **ERGÄNZEN – Vorschau:** Helle und dunkle Ansicht mit Beispieldaten. Chats und private Dateipfade vor Veröffentlichung entfernen.

## Starten

Nach der Einrichtung die Desktop-App **Phenex** öffnen. Sobald „Bereit · Lokal“ erscheint, kann eine Nachricht gesendet werden.

| Bedienung | Wirkung |
| --- | --- |
| Enter | Nachricht senden |
| Shift+Enter | Zeilenumbruch |
| Neuer Chat | Neue Unterhaltung |
| Kopieren | Antworttext kopieren |
| Stop-Knopf | Generierung zwischen Tokens abbrechen |
| Hintergrundtraining | Separaten Trainingsprozess steuern |

## Einrichtung

Im Projekt-Hauptordner:

```bash
python3 Chat/setup_desktop.py
```

Das Skript erstellt `Chat/.venv`, installiert die festgelegten Anforderungen, baut Backends und erzeugt `dist/Phenex.app` plus Desktop-Verknüpfung. Gewichte und Tokenizer werden separat benötigt.

Ein direkter Start mit eigenen Pfaden ist möglich:

```bash
Chat/.venv/bin/python Chat/app.py --model Weights/dein_modell.safetensors --tokenizer Tokenizers/dein_tokenizer.txt
```

Die Beispielpfade müssen durch vorhandene Dateien ersetzt werden.

## Welche Dateien machen was?

| Datei | Aufgabe |
| --- | --- |
| `app.py`, `theme.py` | Fenster, Nachrichten, Eingabe und Darstellung |
| `storage.py` | Lokale Chatverwaltung |
| `backend.py`, `Backend.cpp` | Verbindung zur C++-Generierung |
| `training.py` | Trainingsdialog und Prozesssteuerung |
| `build_backend.py` | C++-Backends bauen |
| `setup_desktop.py`, `make_app.py` | Umgebung und lokale App einrichten |

## Lokale Speicherorte

- Chatverlauf: `~/Library/Application Support/Phenex/chats.json`
- Trainingssteuerung und Status: `~/Library/Application Support/Phenex/`
- App-Log: `~/Library/Logs/Phenex/app.log`
- Modelle und Tokenizer: gewählte Dateien im Projekt

Der Chat speichert Nachrichten lokal. Die Generierung nutzt keine Online-Modell-API. Einrichtung und Daten-/Gewichtedownloads können Netzwerkzugriff benötigen.

## Hintergrundtraining und Bilder

Das Training läuft als eigener Prozess und kann bei geschlossenem Chat weiterlaufen. Modus, Zeitbudget und Pause sind verstellbar; neue Datenquellen werden vor dem Lauf festgelegt.

Bildfunktionen benötigen einen passenden Encoder und trainierten Projector. Ein Bild anhängen allein ersetzt deren Training nicht.

## Eigenes App-Icon

`Chat/assets/icon.png` durch das eigene PNG ersetzen und danach ausführen:

```bash
Chat/.venv/bin/python Chat/make_app.py --desktop
```

## Tests und typische Probleme

```bash
Chat/.venv/bin/python Chat/test_desktop.py
Chat/.venv/bin/python Chat/test_training.py
```

| Problem | Prüfen |
| --- | --- |
| Neue Einstellungen fehlen | App mit Cmd+Q vollständig beenden und neu öffnen |
| Modell startet nicht | Pfad, Checkpointformat und zugehörigen Tokenizer prüfen |
| App nach Projektumzug defekt | Einrichtung am neuen Projektort wiederholen |
| Antworten sind unpassend | Modell und Trainingsqualität prüfen; UI ändert die Gewichte nicht |

Die App nutzt den lokalen Projektordner und ihre Python-Umgebung. Sie ist noch kein unabhängig verteilbares App-Bundle.

**ERGÄNZEN:** Bekannte UI-Probleme und ein Beispiel der erwarteten Ausgabe mit einem dokumentierten Checkpoint.
