# Phenex – Modellstände

Dieser Ordner enthält trainierte Gewichte und gegebenenfalls den Zustand zum Fortsetzen eines Trainings.

[Projektübersicht](../README.md) · [Training](../Train/README.md) · [Tokenizer](../Tokenizers/README.md)

## Welcher Stand ist wofür?

| Datei oder Verzeichnis | Bedeutung |
| --- | --- |
| `latest.safetensors` im Text-Ausgabeordner | Letzter gespeicherter Stand inklusive verfügbarer Optimizer- und Datenzustände |
| `best.safetensors` im Text-Ausgabeordner | Bester nach der verwendeten Validierung ausgewählter Stand |
| `Background/` | Eigene Hintergrund-Trainingsläufe |
| `Programming/` | Vorgesehene separate Ausgabe gemischter Läufe |
| `Instruction/` | Vorgesehene separate Ausgabe der Frage-Antwort-Anpassung |
| `Vision/` | Encodergewichte und Herkunftsnachweise |
| Multimodaler Ausgabeordner | Eigenes Format mit `model.json` und zugehörigen Gewichtsdateien |

Ordnernamen sind eine Konvention. Für den konkreten Lauf gilt der in der App gewählte Ausgabeordner.

## Laden oder fortsetzen

Zur Textgenerierung werden passende Modellgewichte und Tokenizer benötigt. Zum genauen Fortsetzen kommen Optimizer-Zustand, Datenposition, Zufallszustände und unveränderte Datenbedingungen hinzu.

Bei einem neuen Datenbestand einen neuen Ausgabeordner anlegen und das bisherige Modell als Quelle verwenden. Zum Wiederaufnehmen desselben Laufs dessen Ausgabeordner beibehalten.

## Warum Safetensors?

Das Dateiformat speichert Tensorwerte binär samt Metadaten. Es ist deshalb keine lesbare Textliste der Gewichte. Dateien nicht mit einem Texteditor verändern.

## Modellkarte pro veröffentlichtem Modell

**ERGÄNZEN:** Für jeden geteilten Stand eine kleine Modellkarte anlegen:

| Angabe | Wert |
| --- | --- |
| Name und Version | ERGÄNZEN |
| Architektur und Parameterzahl | ERGÄNZEN |
| Tokenizer-Datei und Fingerprint | ERGÄNZEN |
| Datenquellen und Lizenzen | ERGÄNZEN |
| Trainingsschritte und Rezept | ERGÄNZEN |
| Validierung und unabhängige Tests | ERGÄNZEN |
| Grenzen und vorgesehene Nutzung | ERGÄNZEN |
| Lizenz des Modellstands | ERGÄNZEN |
| Dateigröße und SHA256 | ERGÄNZEN |

## Weitergabe und Sicherung

Eine Code-Lizenz legt nicht automatisch die Lizenz aller Gewichte fest. Encoder und Datensätze haben eigene Nachweise. Große Modellstände getrennt von normalen Code-Commits verwalten und vor umfangreichen Experimenten sichern.
