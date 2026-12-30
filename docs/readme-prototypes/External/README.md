# Phenex – externe Komponenten

Übersicht der Abhängigkeiten, die im Projekt eingebunden werden.

[Projektübersicht](../README.md)

## MLX

`External/mlx` enthält die für Phenex verwendete MLX-Quellbasis. CMake bindet sie über das Projekt-Buildsystem ein. Die tatsächliche GPU-Ausführung benötigt die erzeugten Metal-Komponenten.

**ERGÄNZEN:** Genaues Upstream-Repository, verwendeter Commit/Tag und Vorgehen zum erneuten Beschaffen dieser Revision. Eine vorhandene Arbeitskopie nicht ohne Abgleich durch eine andere Version ersetzen.

## Zuständigkeiten

| Bestandteil | Dokumentation |
| --- | --- |
| Phenex-Code | Projekt-README und `Train/` |
| MLX | Original-README und Lizenz in `External/mlx` |
| Python-UI-Abhängigkeiten | `Chat/requirements.txt` |
| Vortrainierter Bild-Encoder | Nachweise bei den Encodergewichten unter `Weights/Vision/` |

Diese Vorlage ersetzt keine Originaldokumentation externer Bibliotheken. READMEs und Lizenzdateien im Upstream-Verzeichnis bleiben unverändert.

## Versionspflege

Vor einem Update Builds, GPU-Vergleiche, Gradienten- und Checkpointtests prüfen. Anschließend getestete Version und bekannte Unterschiede dokumentieren.

**ERGÄNZEN:** Tabelle mit Komponente, Version/Revision, Quelle, Lizenz und lokalen Änderungen.
