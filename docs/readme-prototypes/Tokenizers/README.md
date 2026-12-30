# Phenex – Tokenizer

Gespeicherte Byte-Level-BPE-Vokabulare und Zusammenfassungsregeln für die Umwandlung von Text in Token-IDs.

[Projektübersicht](../README.md) · [Modellstände](../Weights/README.md)

## Welche Datei verwenden?

Immer den zum Checkpoint gehörenden Tokenizer wählen. Für den bisherigen 8192er Lauf liegt hier `phenex_bpe8192.txt`.

Ein gleich großes Vokabular genügt nicht: Token-IDs müssen dieselben Bytefolgen und Regeln bezeichnen. Das Modell prüft die gespeicherte Tokenizer-Kennung.

## Funktionsweise

1. Eingabetext wird als Bytes betrachtet.
2. BPE fasst gelernte häufige Bytefolgen zu Tokens zusammen.
3. Das Modell verarbeitet deren IDs.
4. Beim Decodieren werden die Bytefolgen wieder zusammengesetzt.

Die ersten 256 IDs bilden einzelne Bytes ab. Zusätzliche Einträge entstehen durch BPE-Regeln. Das genaue Format implementieren `Train/Tokenizer.h` und `Train/Tokenizer.cpp`.

## Neues Training oder Weitertraining?

| Vorhaben | Vorgehen |
| --- | --- |
| Bestehende Gewichte weitertrainieren | Vorhandenen zugehörigen Tokenizer beibehalten |
| Neues Vokabular ausprobieren | Eigenen Tokenizer und kompatibles neu initialisiertes Modell verwenden |
| Nur zusätzliche Programmierdaten laden | Tokenizer nicht neu trainieren |

## Reproduzierbarkeit

**ERGÄNZEN:** Pro Tokenizer Dateiname, Vokabulargröße, Fingerprint, Trainingsquelle/Revision und Lernparameter notieren. Tokenizer und zugehörigen Checkpoint gemeinsam sichern.

## Häufige Probleme

- Vokabulargröße falsch: Konfiguration, Modell und Tokenizer vergleichen.
- Fingerprint falsch: Den tatsächlich zum Modell gehörenden Tokenizer auswählen.
- Datei fehlt: Pfad und Arbeitsverzeichnis prüfen.

Große oder lokal erzeugte Tokenizerdateien nur entsprechend der Repository-Regeln veröffentlichen.
