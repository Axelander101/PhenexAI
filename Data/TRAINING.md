# Einstellungen fuer den 1-GB-Mix

Der bestehende GPU-Code und das bisherige Xcode-Scheme C++_NeuralNetwork bleiben aktiv.
Aktuell sind in Train/main.cpp acht Bloecke, Batchgroesse 64 und ein schrittbasierter Lernratenplan eingestellt:

```cpp
constexpr bool shouldTrain = true;
constexpr bool continueTraining = false;
constexpr std::size_t epochs = 1;
constexpr std::size_t modelSize = 256;
constexpr std::size_t hiddenSize = 1280;
constexpr std::size_t contextSize = 256;
constexpr std::size_t blockCount = 8;
constexpr std::size_t batchSize = 64;
constexpr std::size_t validateEvery = 10000;
constexpr double learningRate = 0.0001;
constexpr double gradientClip = 1.0;
constexpr bool useLearningRateSchedule = true;
constexpr double minimumLearningRate = 0.00001;
constexpr std::uint64_t warmupLearningRateSteps = 1000;
constexpr std::uint64_t decayLearningRateSteps = 50000;
```

Diese Architektur hat 7.033.600 Parameter. Der Lernratenplan ist ein Versuch,
kein gemessenes Optimum. learningRate ist seine Hoechstrate und bleibt bei 0.0001.
Die Rechnung in Trainer.h verwendet ausschliesslich den gespeicherten AdamW-Zaehler:

- Schritte 0 bis 1000: linear von 0.00001 auf 0.0001 aufwaermen.
- Anschliessend ueber 50000 Schritte linear auf 0.00001 absenken.
- Ab Schritt 51000 bei 0.00001 bleiben.

Ein Schritt ist ein Trainingsbatch. Die Dauer ist unabhaengig von der Uhrzeit;
Validierung und Pausen lassen den Schrittzaehler nicht weiterlaufen. Im Terminal
werden der geladene AdamW-Schritt und die Lernrate angezeigt. Fuer eine konstante
Lernrate useLearningRateSchedule = false setzen.

Der Plan selbst steht in main.cpp; der Checkpoint speichert die aktuelle Lernrate,
AdamW-Speicher und Schrittzahl. Die Planeinstellungen beim Fortsetzen gleich lassen.
Dann wird nach dem Laden anhand der Schrittzahl genau die naechste Lernrate
berechnet. Bei einem bereits weit trainierten Modell beginnt kein neuer Warmup.
Laedt der Trainer den besten Stand, folgt die Lernrate der Schrittzahl dieses Stands.

## Starten, Speichern und Fortsetzen

Der neue Checkpoint ist:
Weights/phenex_8blocks_mix1GB_context256.safetensors

initialCPUWeights bleibt leer. Der erste Lauf startet damit mit Zufallsgewichten
und neuem AdamW-Zustand. Die bisherigen Gewichtsdateien bleiben erhalten.
Fuer einen spaeteren Lauf desselben Modells continueTraining = true setzen.
Damit werden genau dieser Checkpoint und dessen AdamW-Speicher geladen;
der unveraenderte Lernratenplan wird nach dem Laden anhand des gespeicherten Zaehlerstands fortgesetzt.
Mit Cmd+R im bisherigen Scheme starten. Fuer Training Run = Release verwenden.
Es wurde kein langes Training automatisch gestartet.

## Warum seltener validieren?

Eine volle Validierung verarbeitet jetzt rund 20 MB. Alle 500 Batches waere das
bei diesem Datensatz sehr haeufig. 10000 Batches liefern etwa sechs
Zwischenpruefungen pro Epoche plus die Pruefungen vor dem Lauf und am Epochenende.
Der Trainer speichert bei einer Verbesserung und laedt am Ende den besten Stand.
Eine groessere Zahl bedeutet auch mehr moeglichen Fortschrittsverlust zwischen
zwei gespeicherten Zwischenstaenden. Die Zeit pro 10000 Batches erst messen.

## Laufzeit einschaetzen

Mit Kontext 256 ergeben sich 3,906,248 Trainingsfenster,
also 61.036 Batches pro Epoche bei Batchgroesse 64.
Eine Epoche entspricht in deinem Lader dieser Anzahl zufaellig gezogener Fenster,
nicht einem garantiert lueckenlosen einmaligen Durchlauf durch alle Dokumente.

Schaetzung:
Epochenzeit = 61036 * gemessene Sekunden pro Trainingsbatch + Validierungszeit

Beispiele ohne zusaetzliche Validierungszeit:
- 0,10 s pro Batch: etwa 1,7 Stunden
- 0,20 s pro Batch: etwa 3,4 Stunden
- 0,30 s pro Batch: etwa 5,1 Stunden

Wenn deine genannten 1657 Sekunden fuer etwa 40 MB bei denselben Einstellungen
galten, laege eine rein lineare Hochrechnung fuer 1 GB bei rund 11,5 Stunden.
Das ist kein gemessener Wert fuer die neue Acht-Block-Konfiguration; die veraenderte Validierung,
Aufwaermphase und tatsaechliche GPU-Geschwindigkeit beeinflussen ihn.
Darum zuerst eine Epoche beziehungsweise einen ueberschaubaren Teil testen.

## Qualitaet beurteilen

Validierungsfehler auf genau diesem neuen Split und mehrere feste Starttexte
mit unveraenderter Temperatur vergleichen. Fruehere Loss-Werte auf dem alten
Validierungstext sind kein direkter Vergleichsmassstab. Zusaetzliche Epochen
nur fortsetzen, solange Validierung und Textqualitaet sinnvoll profitieren.
Mehr Daten allein garantieren bei diesem kleinen Modell keinen zusammenhaengenden Text.
