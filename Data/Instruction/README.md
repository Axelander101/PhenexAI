# Deutsche Frage-Antwort-Daten fuer Phenex

Originaler synthetischer Startdatensatz: 1005 Trainingsdialoge mit 1054 Frage-Antwort-Paaren; 190 Validierungsdialoge mit 201 Paaren.

Enthalten sind kurze Wissensfragen, Textverstaendnis, Rechnen, Sachaufgaben, Listen, Einheiten, Formatvorgaben, Rueckfragen und kurze Dialoge. Dazu kommen C++-/Python-Grundlagen und Programmbeispiele. Alle 91 enthaltenen vollstaendigen Programme wurden separat kompiliert beziehungsweise ausgefuehrt und ihre Ausgaben kontrolliert. Diese Pruefung der Daten ist keine Ausfuehrungsfunktion in Phenex.

## Verwendung in der Desktop-App

1. Hintergrundtraining oeffnen und Trainingsart **Text** waehlen.
2. Als Quellmodell die vorhandenen Sprachgewichte verwenden, zum Beispiel `Weights/phenex_Vaocab8192_optimized.safetensors`, mit dem dazugehoerigen Tokenizer.
3. Als Trainingstext `Data/Instruction/training.txt` waehlen.
4. Als Validierungstext `Data/Instruction/validation.txt` waehlen.
5. Einen eigenen neuen Ausgabeordner verwenden, zum Beispiel `Weights/Instruction/phenex-qa`.
6. Training starten. Die bisherigen Textdaten muessen nicht ersetzt werden.

Fuer den aktuellen Trainer **die TXT-Dateien verwenden**. Die JSONL-Dateien enthalten dieselben Beispiele in strukturierter Form fuer eine spaetere Erweiterung des Trainings. Sie sind keine Bild-Datensaetze und gehoeren nicht in den Modus Bilder + Text.

## Format

```text
Frage: Wie heisst du?
Antwort: Ich heisse Phenex.

Frage: Welche Zahl ist groesser: 4 oder 9?
Antwort: 9 ist groesser als 4.
```

In den eigentlichen Dateien stehen korrekte Umlaute. Kurze mehrstufige Dialoge behalten ihre aufeinanderfolgenden Frage-/Antwort-Zeilen. Codebloecke stehen innerhalb der Antworten und enthalten keine Codekommentare.

## Umfang und Grenzen

Dies ist ein kleiner Startdatensatz, kein Ersatz fuer ein umfangreich vortrainiertes Sprachmodell und kein umfassender Programmierkorpus. Er vermittelt Antwortmuster und einfache Aufgaben; er garantiert keine allgemein richtigen Antworten oder fehlerfreien Code.

Die Validierung enthaelt andere vollstaendige Beispiele. Manche Aufgaben nutzen aehnliche Vorlagen mit anderen Werten. Damit prueft sie vor allem diese Aufgabenfamilien und ist kein unabhaengiger Wissens- oder Programmierbenchmark.

Mit deinem BPE-Vokabular von 8192 Tokens hat der laengste Trainingsdialog 219 Tokens. Alle Dialoge passen einzeln in 256 Tokens. Der aktuelle Texttrainer waehlt aber zufaellige Fenster im gesamten Text: Er beachtet keine Dialoggrenzen und berechnet den Fehler auch auf Fragetokens. Ein gesonderter Trainer mit Antwortmaskierung waere der naechste Schritt fuer gezieltes Instruction-Tuning.

Der Datensatz ergibt im aktuellen Texttrainer etwa 169 Trainingsfenster. Bei effektivem Batch 64 sind das nur wenige Gewichtsupdates pro Epoche. Eine Epoche bedeutet deshalb noch keine nennenswerte Anpassung. Beurteile Fortschritt anhand der getrennten Validierung und neuer eigener Fragen, nicht anhand auswendig gelernter Trainingsantworten.

## Programmieren und echte Ausfuehrung

Programmierdaten koennen Phenex helfen, Code zu formulieren und zu erklaeren. Fuer selbststaendiges Testen oder Kompilieren braucht die Anwendung zusaetzlich ein Werkzeugprotokoll, Compiler/Interpreter, eine isolierte Ausfuehrungsumgebung mit beschraenkten Rechten und Ressourcen sowie die Rueckgabe von Ausgaben und Fehlermeldungen an das Modell. Diese Ausfuehrungsschicht wird durch die Daten nicht eingerichtet.

`manifest.json` nennt Kategorien und Datei-Pruefsummen; `quality_report.json` enthaelt Tokenzahlen und `programming_checks.json` die Ergebnisse der Codepruefung.
