# Phenex Programmierdaten

Separater Datenbestand, die bisherigen `Data/training.txt` und `Data/validation.txt` bleiben unveraendert.

- `training.txt`: 57.688 Frage/Antwort-Beispiele, 96.975.092 Bytes (~97 MB).
- `validation.txt`: 1.757 getrennte Beispiele, 2.989.116 Bytes (~3 MB).
- `training.jsonl.gz` und `validation.jsonl.gz`: dieselben Beispiele mit ID und Sprachkennzeichnung.
- `manifest.json`: Filter, Dateihashes, Sprachverteilung und Einschraenkungen.
- `SOURCE_CARD.md` und `LICENSE.txt`: Herkunft und Apache-2.0-Lizenz.

Quelle: https://huggingface.co/datasets/glaiveai/glaive-code-assistant-v2
Revision: `cf9b79f2cd8324c2f6a25f5db147a943f86f4bcd`.
Glaive bezeichnet die Quelldaten als synthetisch. Die Erklaerungen sind ueberwiegend Englisch.

Enthalten: Python, C++, C, JavaScript, TypeScript, Java, C#, Go, Rust, SQL, PHP, Ruby, Swift und Kotlin.
Pro Sprache hoechstens 12 MiB, um die starke Python-Dominanz der Quelle zu verringern. Die Sprachkennzeichnung richtet sich nach dem laengsten erkannten Codeblock; einzelne Beispiele koennen mehrere Sprachen enthalten. Die Verteilung ist nicht gleichmaessig: fuer TypeScript, Swift und Kotlin enthaelt die Quelle weniger Beispiele.

Automatische Bereinigung: Laengenfilter, UTF-8/Steuerzeichen, geschlossene Codebloecke, unterstuetzte Sprachkennzeichnung, exakte normalisierte Fragen-/Antwort-Duplikate, unvollstaendige Platzhalter sowie konservative Themen- und Schluesselmusterfilter. Python-Codebloecke wurden mit `ast.parse` auf Syntax geprueft. Der heruntergeladene Code wurde nicht ausgefuehrt und andere Sprachen wurden nicht vollstaendig kompiliert. Das garantiert keine sachliche Korrektheit. Nahe Duplikate koennen verbleiben.

Die Aufteilung erfolgt reproduzierbar ueber den Hash der normalisierten Frage (ca. 3 % Validierung). Exakte normalisierte Fragen und Antworten sind insgesamt dedupliziert. Kein kuenstliches Aufblaehen durch Wiederholungen.

Der Trainer nutzt weiterhin zufaellige Tokenfenster und Next-Token-Loss auf allen Tokens. Das ist gemischtes Weitertraining, noch kein antwortmaskiertes Instruction-Tuning. Bei Kontext 256 passen laengere Aufgaben nicht vollstaendig in ein Fenster.

Erneut herunterladen/bereinigen:

`python3 Scripts/download_programming_data.py --output Data/Programming-neu`

Das Skript verweigert das Ueberschreiben bestehender Trainingsdateien.
