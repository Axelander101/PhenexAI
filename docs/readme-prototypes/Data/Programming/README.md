# Phenex – Programmierdaten

Separater, automatisch bereinigter Programmierkorpus mit Frage-Antwort-Beispielen und eigener Validierung.

[Datenübersicht](../README.md) · [Gemischtes Training](../../Train/README.md)

## Umfang

| Datei | Beispiele | Größe |
| --- | ---: | ---: |
| `training.txt` | 57.688 | 96.975.092 Bytes, etwa 97 MB |
| `validation.txt` | 1.757 | 2.989.116 Bytes, etwa 3 MB |

Enthalten sind Python, C++, C, JavaScript, TypeScript, Java, C#, Go, Rust, SQL, PHP, Ruby, Swift und Kotlin. Fragen und Erklärungen sind überwiegend Englisch. Die Sprachen sind unterschiedlich stark vertreten.

## Herkunft und Lizenz

Quelle: [Glaive Code Assistant v2](https://huggingface.co/datasets/glaiveai/glaive-code-assistant-v2).

- Revision: `cf9b79f2cd8324c2f6a25f5db147a943f86f4bcd`
- Lizenz laut Quelle: Apache-2.0; Nachweis in `LICENSE.txt` und `SOURCE_CARD.md`
- Ursprung: synthetische Programmieraufgaben und Antworten
- Genaue Prüfsummen, Sprachzahlen und Filter: `manifest.json`

## Bereinigung

Die Auswahl begrenzt Länge und Datenmenge pro Sprache, entfernt exakte normalisierte Fragen-/Antwort-Duplikate und prüft unter anderem Kodierung, geschlossene Codeblöcke und Platzhalter. Python-Codeblöcke wurden mit `ast.parse` syntaktisch geprüft.

Der heruntergeladene Code wurde nicht ausgeführt. Andere Sprachen wurden nicht vollständig kompiliert. Nahe Duplikate und sachlich falsche Lösungen können verbleiben.

## Verwendung

In der App den Datenmix aktivieren, die beiden Programmierdateien auswählen und mit 30 % Programmierdaten beginnen. Der bisherige Sprachbestand bleibt separat erhalten. Passenden Modell-Tokenizer verwenden und einen eigenen Ausgabeordner wählen.

Der Trainer lernt weiterhin aus Tokenfenstern mit Next-Token-Loss. Das ist gemischtes Weitertraining, noch kein antwortmaskiertes Instruction-Tuning. Längere Beispiele passen nicht vollständig in einen Kontext von 256 Tokens.

## Reproduzieren

Vom Projekt-Hauptordner:

```bash
python3 Scripts/download_programming_data.py --output Data/Programming-neu
```

Das Skript prüft den Hash der festgelegten Quelle und verweigert das Überschreiben bereits vorhandener Ausgabedateien.

## Dateien

`training.jsonl.gz` und `validation.jsonl.gz` enthalten dieselben Beispiele mit ID und Sprachkennzeichnung. Die Aufteilung erfolgt reproduzierbar nach normalisierter Frage; exakte normalisierte Fragen und Antworten sind zwischen den Aufteilungen getrennt.

**ERGÄNZEN:** Eigenes Ergebnisprotokoll mit Modell-ID, beiden Validierungswerten und unabhängig geprüften Programmieraufgaben.
