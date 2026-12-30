# Bilder mit Phenex

Der Bild-Encoder CLIP ViT-B/32 ist bereits vortrainiert. Seine Bildmerkmale werden mit einem neuen Projector an Phenex angepasst. Der Projector muss mit deinen Bild-Text-Paaren trainiert werden, bevor Phenex sinnvolle Bildantworten geben kann. Die fertigen CLIP-Gewichte allein machen das bestehende Textmodell noch nicht zu einem Bildassistenten.

Die Berechnung bleibt lokal. Bild-Encoder, Projector, LanguageModel und Training sind C++/MLX in `Train`. Python in `Chat` übernimmt Dateiauswahl, Bedienung und die Verbindung zum C++-Prozess.

## Start in der App

1. Phenex einmal vollständig beenden und neu öffnen.
2. Links **Hintergrundtraining** öffnen und bei **Trainingsart** **Bilder + Text** wählen.
3. Das bisherige Textmodell und dessen Tokenizer als Ausgangspunkt verwenden.
4. Zwei JSONL-Dateien mit Bild-Text-Paaren auswählen: Training und Validierung.
5. Zunächst **Phenex zusätzlich zum Projector mittrainieren** ausgeschaltet lassen.
6. **Starten / fortsetzen** drücken. Modus, Aktivität, Netzteil-Regel und Pause bleiben während des Trainings verstellbar.

Der Bild-Batch ist standardmäßig 4, einstellbar von 1 bis 8. Das ist unabhängig vom effektiven Text-Batch 64. Der Wärmeschutz verwendet weiterhin die macOS-Wärmestufen, keine Temperatur in °C.

Nach dem Training im Chat mit **＋** ein Bild auswählen und eine Frage schreiben. Die Auswahl bleibt für weitere Fragen aktiv, bis du das Bild über **×** entfernst. Das Bild und die aktuelle Frage werden gemeinsam verarbeitet. Bild-Fragen nutzen derzeit keinen vollständigen mehrstufigen Gesprächsverlauf. Bereits gespeicherte Antworten bleiben im Chat; Bilddateien werden nur als lokale Pfade referenziert, nicht in den Chat kopiert.

Das Bildmodell wird beim ersten Bedarf geladen. Wenn nach weiterem Training neue Gewichte verwendet werden sollen, das angehängte Bild entfernen und erneut auswählen oder die App neu öffnen. Der Textprozess und der Bildprozess haben getrennte Modellinstanzen.

## Datenformat

Eine JSON-Zeile pro Beispiel; Pfade sind absolut oder relativ zur jeweiligen JSONL-Datei.

```json
{"image":"bilder/fahrrad.png","caption":"Ein rotes Fahrrad steht vor einem Haus."}
{"image":"bilder/hund.jpg","question":"Was macht der Hund?","answer":"Der Hund liegt auf einer Decke."}
```

Ohne `question` wird **Beschreibe das Bild.** verwendet. `caption` und `answer` sind alternative Antwortfelder. Der Trainingsfehler wird nur auf die Antwort und deren Abschluss angewendet. Bildplätze, Fragetext und Padding tragen nicht zum Loss bei.

Training und Validierung brauchen getrennte Bilddateien. Teile nach Bildern auf, nicht nach einzelnen Beschreibungen desselben Bildes. Gleiche Dateipfade in beiden Aufteilungen werden abgelehnt. Exakte Kopien unter anderen Dateinamen solltest du zusätzlich vermeiden.

Mit deinem Kontext von 256 Plätzen belegen Bilder 49 Plätze. Für Frage und Antwort bleiben zusammen höchstens 207 Textplätze. Zu lange Beispiele werden gezählt und ausgelassen; fehlen passende Beispiele vollständig, meldet das Programm einen Fehler. Für ausführliche Beschreibungen kann später ein größerer Kontext sinnvoll sein.

## Optionaler Funktionstest mit einfachen Formen

Mit dem bestehenden Python der App:

```sh
Chat/.venv/bin/python Train/create_vision_demo.py
```

Das erzeugt ausschließlich kleine synthetische Bild-Text-Beispiele unter `Data/Images/Demo`. Wähle anschließend deren `training.jsonl` und `validation.jsonl` sowie einen eigenen Modell-Ausgabeordner für den Test. Diese wenigen Beispiele dienen zum Kennenlernen und Prüfen; sie ersetzen keine vielfältigen realen Bilddaten.

## Zweite Trainingsphase

Wenn der Projector gelernt hat, kann zusätzlich Phenex angepasst werden:

1. Den ersten Lauf stoppen und speichern.
2. Als **Quellmodell** dessen `best/model.json` auswählen.
3. Einen **neuen Ausgabeordner** für die zweite Phase wählen.
4. **Phenex zusätzlich zum Projector mittrainieren** aktivieren.

Dabei werden die bereits gelernten Sprach- und Projector-Gewichte übernommen und neue AdamW-Zustände begonnen. Im selben Ausgabeordner setzt das Programm hingegen exakt die gespeicherte Trainingsart fort; ein geänderter Trainingsmodus wird dort abgelehnt.

## Dateien und Optimierungen

| Datei | Aufgabe |
| --- | --- |
| `ImageProcessor.h/.cpp` | Bild laden, EXIF beachten, sRGB/Transparenz vereinheitlichen, skalieren, zuschneiden, normalisieren |
| `VisionEncoder.h/.cpp` | Fester CLIP-Bild-Encoder mit 49 Bildvektoren der Breite 768 |
| `VisionProjector.h/.cpp` | Trainierbares MLP von Bildmerkmalen auf Phenex' Modellbreite |
| `MultimodalDataset.h/.cpp` | JSONL einlesen, Fragen/Antworten tokenisieren, Antwortmasken erzeugen |
| `MultimodalModel.h/.cpp` | Bild-Prefix, maskierter Loss, Backpropagation, Generierung und zusammengehörige Checkpoints |
| `VisionFeatureCache.h/.cpp` | Bildmerkmale im RAM und begrenzt auf der Platte zwischenspeichern |
| `VisionTrainer.h/.cpp` | Training, Validierung, Wärmeregelung und Fortsetzen |
| `VisionMain.cpp` | Separater Einstiegspunkt für Bildtraining und Bildgenerierung |
| `setup_vision.py` | Originalgewichte herunterladen, SHA256 prüfen und nur Vision-Gewichte ablegen |

Aktiv sind BF16-Matrixprodukte, fusionierte Q/K/V-Projektionen, optimierte bidirektionale Attention und ein kompilierter Forward des festen Encoders. Die Bildvorbereitung nutzt für CLIP bikubisches Skalieren mit Antialiasing und mittigem Zuschnitt. Der generische ImageProcessor unterstützt weiterhin bilineares Skalieren.

Der Feature-Cache hält standardmäßig 128 Bilder im RAM und ungefähr 1 GiB auf der Platte. Die Begrenzung wird regelmäßig geprüft; kurzzeitig kann der Umfang etwas darüberliegen. Auf der Platte werden Features als float16 abgelegt. Cache-Schlüssel enthalten Encoder-Fingerprint, Bildpfad, Dateigröße, Änderungszeit und die Vorverarbeitungsversion. Ändert sich einer dieser Werte, werden die Features neu berechnet. Der Cache enthält keine trainierbaren Gewichte.

Das neue Bildtraining führt einen Gewichtsupdate pro Bild-Batch aus. Es verwendet die vorhandenen kompilierten AdamW-Updates; der gesamte multimodale Trainingsschritt ist noch kein gemeinsam kompilierter Graph. Der feste Encoder wird nicht rückwärts berechnet. Bei eingefrorenem Sprachmodell werden dessen Checkpoints ohne unbenutzte AdamW-Zustände gespeichert; das spart ungefähr zwei Drittel der Sprachmodell-Dateigröße. Im Projector-Modus bleiben Phenex' Gewichte unverändert, auch wenn zur Berechnung des Bildgradienten durch Phenex zurückgerechnet wird.

## Gewichte

- `Weights/Vision/clip-vit-base-patch32/vision.safetensors`: heruntergeladener, fester Bild-Encoder, etwa 334 MiB.
- Gewählter Ausgabeordner, standardmäßig `Weights/Multimodal/phenex-images`:
  - `latest/model.json`: letzter Stand mit Sprachmodell-/Projector-Dateien und Trainingsfortschritt.
  - `best/model.json`: bester vollständig validierter Stand.
- `Data/Images/FeatureCache`: erzeugte Bildmerkmale.

Ein Checkpoint besteht aus dem Manifest und den dort genannten Safetensors-Dateien. Diese zusammen aufbewahren. Encoder und Tokenizer müssen ebenfalls erhalten bleiben. Das Manifest wird erst nach beiden Gewichtsdateien atomar ersetzt; eine Dateisperre schützt gleichzeitiges Laden und Speichern. Vorherige, selbst erzeugte Snapshot-Dateien werden nach erfolgreicher Speicherung ersetzt, damit nicht unbegrenzt Checkpoints anwachsen.

Der erste Encoder-Download lädt rund 605 MB herunter, prüft die Original-Prüfsumme und behält etwa 334 MiB Vision-Gewichte. Die temporären Gesamtgewichte werden anschließend entfernt. Keine PyTorch-Abhängigkeit, kein Python-Modell im laufenden Chat. Quelle und Lizenz liegen neben dem Encoder.

Quelle: [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32), festgelegte Revision `4cc56155249b33c56cf4c00db1cb66c4462cd17a`.

## Bauen und prüfen

```sh
Chat/.venv/bin/python Chat/build_backend.py
```

CMake-Einstiegspunkte: `PhenexVision` für Bildtraining, `phenex_vision_backend` für die App, `vision_checks` und `image_processor_checks` für Tests. `VisionMain.cpp` ist im bisherigen Xcode-Projekt sichtbar und wird dort nicht gleichzeitig mit einer anderen `main.cpp` kompiliert. Für die App ist kein manueller Wechsel der `main` nötig.

In `VisionMain.cpp` sind `shouldTrain`, `continueTraining`, `trainLanguage`, Batchgröße, Epochenzahl und die anfängliche Lernrate einstellbar. Die App startet denselben Code mit den gewählten Dateien und Einstellungen. Beim Fortsetzen wird die gespeicherte Lernrate aus AdamW übernommen; ein eigener Lernratenplan für Bildtraining ist noch nicht eingebaut.
