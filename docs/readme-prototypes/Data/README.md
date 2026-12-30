# Phenex – Trainingsdaten

Hier liegen die Daten für Sprachtraining, Programmiertraining und erste Frage-Antwort-Anpassungen.

[Projektübersicht](../README.md) · [Training](../Train/README.md)

## Welche Datei gehört zu welchem Ziel?

| Pfad | Zweck |
| --- | --- |
| `training.txt`, `validation.txt` | Bisheriger deutscher Sprachkorpus |
| `Programming/` | Separater Programmierbestand mit eigener Validierung |
| `Instruction/` | Kleiner deutscher Frage-Antwort-Startdatensatz |
| `Images/` | Bild-Text-Dateien, sofern angelegt; Bildpfade und zugehörige Texte |
| `Tokenized/` | Abgeleitete Token-Caches |

Die ursprünglichen Sprachdateien müssen für zusätzliche Programmierdaten nicht überschrieben werden.

## Training und Validierung

Trainingsdaten verändern die Gewichte. Validierungsdaten dienen der Auswertung und Checkpoint-Auswahl. Identische Beispiele und möglichst auch eng verwandte Varianten gehören nicht in beide Aufteilungen.

Der Texttrainer liest UTF-8-Text, tokenisiert ihn mit dem zum Modell gehörenden BPE-Tokenizer und bildet verschobene Eingabe-/Zielfenster. Vorbereitete Token-Caches können neu erzeugt werden.

## Datenquellen und Reproduzierbarkeit

Für jeden Datenbestand dokumentieren:

- Quelle, genaue Revision und Abrufdatum.
- Lizenz und erforderliche Attribution.
- Bereinigung und Ausschlussregeln.
- Tatsächliche Dateigröße, Beispielzahlen und SHA256-Prüfsummen.
- Methode der Train-/Validierungsaufteilung und bekannte Qualitätsgrenzen.

Vorhandene Manifeste und Quellenlisten sind die Nachweise. Eine öffentliche Quelle bedeutet nicht automatisch, dass ihr Inhalt beliebig weiterverwendet werden darf; maßgeblich sind die jeweiligen Lizenzangaben.

## Datenmix

Als erster Versuch kann der Trainer 70 % Sprachfenster und 30 % Programmierfenster ziehen. Das ist eine konfigurierbare Ausgangseinstellung, kein gemessener Optimalwert. Beide Validierungswerte beobachten.

## Grenzen

Mehr Daten garantieren keine besseren Antworten. Wiederholungen, fehlerhafte Lösungen und eine unpassende Sprachverteilung können schaden. Die Instruction-Dateien allein stellen den Texttrainer nicht auf antwortmaskiertes Training um.

## Pflege

**ERGÄNZEN:** Anleitung zum erneuten Beschaffen des deutschen Korpus und dessen Prüfergebnisse. Große Datenbestände und generierte Caches entsprechend den Repository-Regeln getrennt vom Programmcode verwalten.

[Programmierdaten](Programming/README.md) · [Instruction-Daten](Instruction/README.md)
