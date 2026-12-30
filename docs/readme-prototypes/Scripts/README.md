# Phenex – Hilfsprogramme

Hilfen für den Build und die Beschaffung reproduzierbarer Programmierdaten.

[Projektübersicht](../README.md) · [Programmierdaten](../Data/Programming/README.md)

## Vorhandene Skripte

| Skript | Zweck |
| --- | --- |
| `build_mlx.sh` | MLX im bestehenden Xcode-/CMake-Buildablauf vorbereiten |
| `download_programming_data.py` | Festgelegte Datenquelle herunterladen, prüfen, filtern und getrennte Ausgaben schreiben |

Die Desktop-Einrichtung liegt separat unter `Chat/setup_desktop.py`.

## Beispiel: Programmierdaten neu vorbereiten

Vom Projekt-Hauptordner:

```bash
python3 Scripts/download_programming_data.py --output Data/Programming-neu
```

Es entstehen Trainings- und Validierungstext, komprimierte JSONL-Dateien, Manifest und Lizenznachweise. Das Ziel muss neu sein. Die Standardauswahl begrenzt die Datenmenge je Sprache.

## Reproduzierbarkeit

Repository-Revision und Quelldatei-Hash sind im Skript festgelegt. Die Ausgabemanifeste enthalten Filter und Prüfsummen. Kein heruntergeladener Code wird durch den Datenaufbereitungsschritt ausgeführt.

## Neue Skripte ergänzen

**ERGÄNZEN:** Name, Zweck, Voraussetzungen, kompletter Aufruf, Eingaben, Ausgaben und Überschreibverhalten. Befehle vor Aufnahme in die Anleitung in einer isolierten Testumgebung prüfen.
