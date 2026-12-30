# Phenex – deutsche Frage-Antwort-Daten

Kleiner synthetischer Startdatensatz für Antwortmuster und einfache Aufgaben.

[Datenübersicht](../README.md) · [Training](../../Train/README.md)

## Umfang

| Aufteilung | Dialoge | Frage-Antwort-Paare |
| --- | ---: | ---: |
| Training | 1.005 | 1.054 |
| Validierung | 190 | 201 |

Die Angaben stammen aus dem vorhandenen Manifest. Bei Änderungen des Bestands müssen sie aktualisiert werden.

## Dateien und Format

- `training.txt`, `validation.txt`: Textformat für den bisherigen Texttrainer.
- `training.jsonl`, `validation.jsonl`: Strukturierte Dialoge für spätere Erweiterungen.
- `manifest.json`: Herkunft, Kategorien und Prüfsummen.
- `quality_report.json`, `programming_checks.json`: Vorhandene Prüfergebnisse.

```text
Frage: Was ist eine Variable?
Antwort: Eine Variable speichert einen Wert unter einem Namen.
```

## Verwendung

Ein vorhandenes Sprachmodell mit seinem Tokenizer verwenden. Die beiden TXT-Dateien im Textmodus auswählen und einen neuen Ausgabeordner anlegen, etwa `Weights/Instruction/phenex_qa_v1`. Die JSONL-Dateien gehören nicht in den Bildmodus.

**Der aktuelle Texttrainer verarbeitet zufällige Fenster und berechnet auch für Fragen einen Fehler.** Er ist damit noch kein spezialisierter Instruction-Trainer. Vollständige Dialoge, Antwortmasken und eine passende Endmarkierung müssen für diesen Trainingsweg gezielt umgesetzt werden.

## Qualität und Grenzen

Die Daten enthalten einfache Wissens-, Rechen-, Textverständnis- und Programmieraufgaben. Die vorhandene Prüfung umfasst 91 vollständige C++-/Python-Programme; sie beschreibt die Datenerstellung, keine Codeausführungsfunktion von Phenex.

Die Validierung enthält teilweise ähnliche Aufgabenfamilien. Sie ist kein unabhängiger allgemeiner Wissensbenchmark. Dieser kleine Bestand reicht allein nicht für einen zuverlässigen Assistenten.

## Herkunft und Lizenz

Herkunft laut Manifest: eigens erstellte synthetische deutsche Beispiele.

**ERGÄNZEN:** Freigabe-/Lizenzentscheidung für diesen eigenen Datenbestand, Erstellungsdatum und verantwortliche Person. Keine externe Lizenz ungeprüft übertragen.

## Nächste Auswertung

**ERGÄNZEN:** Bisheriger Checkpoint, Trainingsrezept und Ergebnisse auf neuen, nicht im Datensatz enthaltenen Fragen.
