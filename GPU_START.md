# Phenex BPE im bisherigen Xcode-Projekt starten

Oeffne `PhenexAi.xcodeproj`, Scheme `C++_NeuralNetwork`, Ziel `My Mac`.
Der Code unter `Train` bleibt das GPU-Programm. Xcode und CMake kompilieren
auch `Train/Tokenizer.cpp` und `Train/RMSNorm.cpp`.

## Neues Modell

`Train/main.cpp` ist auf einen neuen Lauf eingestellt:

```cpp
constexpr bool shouldTrain = true;
constexpr bool continueTraining = false;
constexpr std::size_t vocabularySize = 4096;
```

Mit Cmd+R startet das neue Training. Es wurde bei der Einrichtung noch keine
ganze Epoche gestartet. Vorherige Byte-Modellgewichte bleiben erhalten.

- Tokenizer: `Tokenizers/phenex_bpe4096.txt`
- Neuer Modellpfad: `Weights/phenex_bpe4096_8blocks_mha4_swiglu_rope.safetensors`
- Textquellen: `Data/training.txt` und `Data/validation.txt`
- Wiederverwendbare uint16-Token-Caches: `Data/Tokenized/`

Der Tokenizer hat 256 Byte-Grundtokens plus 3840 gelernte Zusammenfassungen.
Falls er fehlt und noch kein Modell existiert, lernt das Programm ihn einmal
auf 32 MiB ueber die Trainingsdatei verteilter Stichproben. Die Validierung
wird dafuer nicht verwendet. Die Textdateien selbst bleiben unveraendert.
Danach werden beide Dateien verlustfrei tokenisiert. Diese Vorbereitung
laeuft auf der CPU; das eigentliche Modelltraining weiterhin auf der GPU.

Das Modell hat bei Breite 256, FF-Breite 1280 und acht Bloecken 12.067.072
Parameter mit vier Attention-Koepfen, SwiGLU, RMSNorm und RoPE.
Die neue Architektur braucht ein neues Modell; alte Checkpoints bleiben erhalten.
Tokenizer und vorbereitete Token-Caches werden wiederverwendet. Kontext 256 und Batch 64 bleiben bestehen. BF16, optimierte
MLX-Attention und der kompilierte Trainingsschritt bleiben aktiviert.

## Fortsetzen und Generieren

- `shouldTrain=true`, `continueTraining=true`: BPE-Modell und AdamW laden und fortsetzen.
- `shouldTrain=false`: BPE-Modell laden und Text erzeugen.

Modell und Tokenizer zusammen aufbewahren. Ein vorhandener Modellpfad wird
bei einem angeforderten Neustart abgewiesen. Ein fehlender Tokenizer wird
bei vorhandenem Modell nicht automatisch neu gelernt. Checkpoints enthalten
die SHA-256-Kennung des passenden Tokenizers.

Die neue Validierung zeigt Token-Loss und Bits/Byte. Die alten Byte-Losswerte
sind nicht direkt mit dem BPE-Tokenloss vergleichbar.

## Builds und Tests

Das vorhandene Xcode-Target benutzt weiterhin `Scripts/build_mlx.sh` fuer MLX.
Das Hilfsprojekt unter build-main-gpu muss nicht separat geoeffnet werden.

```bash
cmake -S . -B build-main-gpu -G Xcode -DCMAKE_OSX_DEPLOYMENT_TARGET=27.2
cmake --build build-main-gpu --config Release --target gpu_checks --parallel 4
./build-main-gpu/Release/gpu_checks
```

Die Tests umfassen Byte-/UTF-8-Roundtrips, Regeln/Streaming, Cache-Pruefung,
Tokenizerbindung, BPE-GPU-Lernen, Checkpoints und die bisherigen GPU-Tests.
Mehr zur Aufteilung in Header und .cpp-Dateien steht in `Train/README.md`.
