# Phenex – Modell und Training

Dieser Ordner enthält die C++-Bausteine des Sprachmodells und die MLX-GPU-Trainingswege.

> README-Prototyp. Architekturwerte stehen im jeweiligen Startprogramm beziehungsweise Checkpoint; die Tabelle beschreibt ihre Bedeutung.

[Projektübersicht](../README.md) · [Daten](../Data/README.md) · [Gewichte](../Weights/README.md)

## Einstieg

| Datei | Aufgabe |
| --- | --- |
| `main.cpp` | Training oder Generierung über Konstanten wie `shouldTrain` und `continueTraining` |
| `LanguageModel.h/.cpp` | Modellteile verbinden, Loss und Checkpoints |
| `Tokenizer.h/.cpp` | Bytes und BPE-Token-IDs umwandeln |
| `Dataset.h/.cpp` | Daten laden, Token-Caches und Kontextfenster |
| `Trainer.h/.cpp` | Texttraining, Datenmix und Validierung |
| `BackgroundMain.cpp`, `BackgroundTrainer.cpp` | Fortsetzbarer Trainingsprozess für die App |
| `TrainingControl.h/.cpp`, `Thermal.mm` | Pause, Zeitbudget und Wärmezustand |
| `TransformerBlock.h/.cpp` | Attention, FeedForward und Restverbindungen |
| `Attention.h/.cpp` | Kausale Multi-Head-Attention und RoPE |
| `FeedForward.h/.cpp`, `RMSNorm.h/.cpp` | SwiGLU und Normalisierung |
| `Optimizer.h/.cpp` | AdamW und Gradient Clipping |
| `Generation.h/.cpp` | Tokenweise Textgenerierung |
| `VisionMain.cpp` und Vision-/Multimodal-Dateien | Separater Bild-Text-Trainingsweg |

Header beschreiben die Schnittstelle, `.cpp`-Dateien enthalten die Implementierung. Andere Dateien binden Header ein.

## Bauen

Ein vorhandenes Projekt mit MLX unter `External/mlx` vorausgesetzt:

```bash
cmake -S . -B build-main-gpu -G Xcode -DCMAKE_OSX_DEPLOYMENT_TARGET=27.2
cmake --build build-main-gpu --config Release --target PhenexAi_GPU gpu_checks mixed_training_checks --parallel 4
```

Das Backend-Buildskript der App baut deren eigene Ziele. Für längere Läufe wird Release verwendet.

## Architektur und Formen

```text
Token-IDs [B,T]
    → Embedding [B,T,d]
    → Transformerblöcke mit RMSNorm, Attention/RoPE und SwiGLU
    → letzte Normalisierung
    → Ausgabeprojektion [B,T,V]
```

`B` ist die Batchgröße, `T` die Kontextlänge, `d` die Modellbreite und `V` die Vokabulargröße.

Das Texttraining sagt jeweils das nächste Token voraus:

```text
Eingabe:  t0 t1 t2 ...
Ziel:     t1 t2 t3 ...
Loss = Mittelwert(-ln P(Zieltoken | vorherige Tokens))
```

## Wichtige Einstellungen

| Einstellung | Bedeutung |
| --- | --- |
| `modelSize` | Breite der Tokenvektoren |
| `hiddenSize` | Versteckte FeedForward-Breite |
| `blockCount` | Anzahl Transformerblöcke |
| `headCount` | Attention-Köpfe; muss zur Modellbreite passen |
| `contextSize` | Tokens pro Sequenz |
| `batchSize` | Beispiele pro effektivem Update |
| Lernrate und Clipping | Größe und Begrenzung der Gewichtsänderungen |
| BF16 und schnelle Attention | Rechenpfade der GPU |
| Kompilierter Schritt | Wiederverwendung des MLX-Rechengraphen |

**ERGÄNZEN:** Eine kleine Tabelle tatsächlich gemessener Konfigurationen mit Parameterzahl, RAM-Bedarf, Datensatz und Tokens pro Sekunde. Keine geschätzten Werte als Messergebnisse eintragen.

## Training und Fortsetzen

In der App den passenden Checkpoint und Tokenizer wählen. Für einen geänderten Datenlauf einen neuen Ausgabeordner verwenden. Gewichte und gespeicherter AdamW-Zustand werden übernommen; die Datenposition beginnt im neuen Lauf neu.

Für denselben Lauf werden Gewichte, Optimizer, Datenposition und Zufallszustände gemeinsam fortgesetzt. Ein Trainingsabbruch ist über **Speichern und stoppen** vorgesehen.

## Datenmix und Auswertung

`trainer.mixWith(programming, programmingValidation, 30)` ergänzt den zweiten Datenbestand. Die Datenobjekte müssen den Trainer überleben. Der Anteil bezieht sich bei gleicher Kontextlänge auf Kontextfenster und damit Tokens.

Beide Validierungen werden getrennt ausgegeben. Der Misch-Loss für die Checkpoint-Auswahl nutzt dieselben Anteile. Eine Epoche ist ein Budget zufällig gezogener Fenster; kein garantierter einmaliger Durchlauf aller Textstellen.

## Tests

```bash
build-main-gpu/Release/gpu_checks
build-main-gpu/Release/mixed_training_checks
```

Für die Hintergrundprüfungen zuerst das Ziel `background_checks` bauen und anschließend `build-main-gpu/Release/background_checks` starten.

## Grenzen und nächste Schritte

Das normale Texttraining maskiert Fragen nicht aus und berücksichtigt keine Dialoggrenzen. Antwortmaskiertes Instruction-Tuning ist ein geplanter eigener Schritt. Ein geringerer Loss allein belegt weder Faktenwissen noch korrekten Code.

**ERGÄNZEN:** Reproduzierbares Trainingsrezept, Seed, Datenrevision, Checkpoint-ID und ausgewertete Testfragen.
