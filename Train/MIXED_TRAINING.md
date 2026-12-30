# Sprach- und Programmierdaten gemeinsam trainieren

Die bestehende GPU-Pipeline bleibt erhalten: MLX, BF16, kompilierter Trainingsschritt, Gradient Accumulation und AdamW. Es wird kein zweites Modell benoetigt.

## In der App

1. App ganz beenden und neu oeffnen. Hintergrundtraining -> Trainingsart Text.
2. Als Quellmodell den zuletzt gewuenschten trainierten Stand auswaehlen, z.B. `Weights/Background/phenex_Vaocab8192_optimized/latest.safetensors`. Den dazugehoerenden BPE-Tokenizer beibehalten.
3. Trainingstext `Data/training.txt`, Validierungstext `Data/validation.txt`.
4. `Sprach- und Programmierdaten mischen` aktivieren. Programmierdaten `Data/Programming/training.txt`, Programmier-Validierung `Data/Programming/validation.txt`.
5. Startwert 30 % Programmierdaten, 70 % bisherige Sprache. Einen neuen Ausgabeordner unter `Weights/Programming/` verwenden. Der Schalter schlaegt diesen vor.
6. Starten. Ein aktiver alter Lauf muss zuvor mit Speichern und stoppen beendet werden. Die App startet nie einen zweiten Hintergrundlauf parallel.

Bei einem neuen Ausgabeordner werden Gewichte und gespeicherter AdamW-Zustand geladen, aber Datenposition und bester Validierungswert neu begonnen. Der alte Datenfortschritt wird nicht auf die neuen Dateien uebertragen. Das Quellmodell bleibt unveraendert. Ein vorhandenes eigenes `latest.safetensors` setzt hingegen genau diesen Lauf fort; Daten, Anteil und Batch muessen dazu passen.

## Bedeutung des Mixes

Der Anteil gilt fuer Kontextfenster und bei gleicher Kontextlaenge damit fuer trainierte Tokens. Die Rundung wird ueber Batches hinweg ausgeglichen. Die Fenster beider Quellen werden im effektiven Batch verteilt; jede Quelle hat ihren eigenen Zufallszustand. Ein Batch von 64 enthaelt bei 30 % etwa 19 oder 20 Programmierfenster.

Eine gemischte Epoche hat `Sprache.size() + Programmieren.size()` zufaellig gezogene Fenster. Das ist ein Rechenbudget, kein garantierter einmaliger Durchlauf aller Textstellen. Kleine Quellen werden entsprechend dem gewaehlten Anteil mehrfach gezogen. Der Mix garantiert nicht, dass vorhandenes Wissen vollstaendig erhalten bleibt.

Validierung erfolgt getrennt: `Validierung Sprache` und `Programmieren` im Trainingslog. Die Checkpoint-Auswahl nutzt den nach demselben Anteil gewichteten Loss beider Quellen. So wird eine grosse Sprachdatei nicht automatisch das einzige Auswahlkriterium. Beide Einzelwerte und feste deutsche/Programmier-Testfragen beobachten.

Beim Speichern sind beide Dataset-RNGs, Datenposition, Mischanteil und AdamW enthalten. Bei Abbruch innerhalb eines noch nicht aktualisierten Gesamtbatches werden beide Zufallszustaende zurueckgesetzt.

## C++-API

Nach Erzeugen der vier Dataset-Objekte und des Trainers `trainer.mixWith(programming, programmingValidation, 30)` aufrufen. Die Dataset-Objekte muessen den Trainer ueberleben. Ohne diesen Aufruf bleibt der bisherige Ein-Datei-Betrieb erhalten. Das funktioniert fuer `fit` und `fitBackground`.

## Terminal

Zum bestehenden Aufruf von `phenex_background_train` kommen diese Paare hinzu:

`--extra-training Data/Programming/training.txt --extra-validation Data/Programming/validation.txt --extra-percent 30`

Die uebrigen Argumente bleiben `--model`, `--tokenizer`, `--training`, `--validation`, `--output`, `--control`, `--status` und optional `--epochs`.

Dateien aus `Data/Programming` werden nicht in die alte 1-GB-Datei hineinkopiert. Ihre Token-Caches entstehen beim ersten Start automatisch unter `Data/Programming/Tokenized/`. Der vorhandene Tokenizer wird weiterverwendet; kein neues Vokabular auf bestehenden Gewichten trainieren.
