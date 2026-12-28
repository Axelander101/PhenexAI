# Phenex GPU: den Code verstehen

Beginne mit `main.cpp`: Dort stehen `shouldTrain`, `continueTraining`, Modellgroesse,
Lernrate, Pfade und Starttext. Diese Datei verbindet die Bausteine.

## Header und Implementierungen

Jeder Baustein hat jetzt zwei Dateien mit demselben Namen:

- `.h`: Klasse, Membervariablen und Funktionsdeklarationen. Hier siehst du, welche Funktionen es gibt und wie man sie aufruft.
- `.cpp`: Implementierungen. Hier stehen die Berechnungen und die Ablaufsteuerung.

Zum Beispiel steht `Tensor forward(const Tensor& input);` in `Attention.h`.
Die Definition `Tensor Attention::forward(const Tensor& input) { ... }` steht
in `Attention.cpp`. Beim Verstehen einer Berechnung liest du daher die `.cpp`.
Das gilt auch fuer Core, Dataset, Embedding, FeedForward, Generation,
LanguageModel, RMSNorm, Optimizer, Trainer und TransformerBlock.

Andere Dateien binden immer den Header ein, niemals die `.cpp`.
Standardargumente stehen nur in der Deklaration. Xcode kompiliert die neuen
Dateien im bisherigen Target `C++_NeuralNetwork`; CMake baut sie einmal in
`phenex_train` und verlinkt diese Bibliothek mit Hauptprogramm und GPU-Tests.

Die Dateiaufteilung aendert weder die GPU-Berechnungen noch das Checkpointformat.
Der gesamte MLX-Trainingsschritt kann jetzt zusaetzlich als Graph kompiliert werden;
die folgenden Abschnitte erklaeren den Ablauf und den Schalter.

## Byte-Level BPE mit 4096 Tokens

Der aktive Lauf verwendet `Tokenizer.h` und `Tokenizer.cpp`. Die IDs 0 bis 255
stehen immer fuer einzelne Bytes. Weitere 3840 IDs entstehen durch haeufige
Bytepaar-Zusammenfassungen. Auch unbekannte Woerter, Emojis und beliebige Bytes
bleiben darstellbar. Es gibt keine verlustbehaftete Normalisierung und kein UNK.

Vor dem BPE teilt eine feste, bytebasierte Vorverarbeitung Text in begrenzte
Teilstuecke: ASCII-Buchstaben/Unterstriche und nicht-ASCII-Bytes, Ziffern,
Leerraum und Satzzeichen. Das letzte einfache Leerzeichen kann zu einem
folgenden Wort gehoeren. Teile sind hoechstens 64 Bytes lang. Dieses native
Format speichert die eigenen Mergeregeln; es ist kein importiertes GPT-Vokabular.

`trainFile()` lernt deterministisch auf einer verteilten 32-MiB-Stichprobe
ausschliesslich aus training.txt. Danach bleibt der Tokenizer fuer diesen
Trainingslauf fest. Eine SHA-256-Kennung verbindet ihn mit dem Modell und
den vorberechneten Daten. `bindTokenizer()` wird vor dem Training und Laden
aufgerufen. Ein anderer Tokenizer mit ebenfalls 4096 Eintraegen wird abgewiesen.

Dataset speichert BPE-IDs in uint16 statt uint8; die oeffentlichen Batch-IDs
bleiben size_t. Der alte Byte-Konstruktor bleibt fuer Referenztests erhalten.
Die neuen Token-Caches enthalten Kennungen fuer Quelltext, Tokenizer und
Payload. Fehlende, geaenderte oder beschaedigte Caches werden atomar neu
aufgebaut. Training und Validierung benutzen denselben feststehenden Tokenizer.

Die Generierung bekommt den Tokenizer ausdruecklich mitgegeben:
`generate(model, tokenizer, prompt, maxNewTokens, temperature)`.
Token-IDs werden durch ihre gespeicherten Bytefolgen dekodiert.

Der Modellpfad lautet jetzt Weights/phenex_bpe4096_8blocks_mha4_swiglu_rope.safetensors;
Tokenizers/phenex_bpe4096.txt gehoert dazu. Der erste Start ist auf
shouldTrain=true und continueTraining=false vorbereitet. Es wird kein
altes Byte-Modell in ein BPE-Modell umgedeutet. Die vorhandenen Byte-Checkpoints
werden nicht ueberschrieben. BPE benutzt ausschliesslich native Checkpoints;
das alte CPU-Textformat gehoert zur bisherigen Architektur und wird im neuen Modell abgewiesen.

Der groessere Wortschatz vergroessert Einbettung und Ausgabe auf insgesamt
12.067.072 Modellparameter. Die Ausgabe bleibt eine volle Verteilung ueber
alle 4096 Tokens; die One-Hot-Zielmatrix wird jedoch nicht materialisiert.
Die Rueckwaertsrechnung zieht nur an den richtigen Zielindizes eins ab.

## Token-Loss und Bits pro Byte

Token-Loss ist der Mittelwert von -ln(P(Zieltoken)). BPE-Tokens umfassen oft
mehrere Bytes; ein hoeherer BPE-Tokenloss bedeutet deshalb nicht automatisch
schlechtere Vorhersagen als ein niedrigerer Byte-Tokenloss.

Der Trainer zeigt zusaetzlich diese Metrik auf der Validierung an:

```text
Bits/Byte = Summe(-ln(P(Zieltoken))) / (ln(2) * Anzahl dargestellter Ziel-Bytes)
```

Zaehle nur die tatsaechlich vorhergesagten Ziel-Bytes; das erste Eingabetoken
jedes Fensters und nicht verwendete Resttokens gehen nicht in diesen Nenner ein.
Fuer einen strengen Modellvergleich muessen auch Text und Vorhersagebedingungen
vergleichbar sein. Token-Caches sind abgeleitete Dateien und werden nicht in Git aufgenommen.

## In dieser Reihenfolge lesen

| Datei | Aufgabe |
| --- | --- |
| `main.cpp` | Modell anlegen, Training starten oder Gewichte laden, Text erzeugen |
| `Tokenizer.h` / `Tokenizer.cpp` | BPE lernen, speichern, laden und Bytefolgen in Token-IDs umwandeln |
| `Dataset.h` / `Dataset.cpp` | Text als Byte-IDs lesen und Eingabe/Ziel-Fenster bilden |
| `Trainer.h` / `Trainer.cpp` | Batches trainieren, validieren und den besten Stand speichern |
| `LanguageModel.h` / `LanguageModel.cpp` | Alle Modellteile verbinden; Loss, Rueckwaertsrechnung und Checkpoints |
| `Embedding.h` / `Embedding.cpp` | Fuer jede Token-ID einen lernbaren Vektor nachschlagen |
| `PositionEncoding.h` / `PositionEncoding.cpp` | Alte Positionsvektoren als Referenz; im neuen Modell unbenutzt |
| `TransformerBlock.h` / `TransformerBlock.cpp` | Attention und FeedForward mit zwei Restverbindungen verbinden |
| `Attention.h` / `Attention.cpp` | Vier kausale Attention-Koepfe mit RoPE und gemeinsamer Ausgabeprojektion |
| `FeedForward.h` / `FeedForward.cpp` | Drei lineare Projektionen mit SwiGLU-Gating |
| `RMSNorm.h` / `RMSNorm.cpp` | Jeden Tokenvektor ueber seine mittlere quadratische Groesse normalisieren |
| `LayerNorm.h` / `LayerNorm.cpp` | Alte Normalisierung als Referenz; im neuen Modell unbenutzt |
| `Optimizer.h` / `Optimizer.cpp` | Gradienten begrenzen und Gewichte mit AdamW aktualisieren |
| `Generation.h` / `Generation.cpp` | Naechstes Token waehlen und den Kontext erweitern |
| `Core.h` / `Core.cpp` | Tensor-Typen, Geraetewahl und gemeinsame Parameter-Helfer |
| `tests.cpp` | CPU/GPU, Gradienten, Lernen, Dateiformate und Fortsetzen pruefen |

## Die Formen verstehen

- `B`: Anzahl Sequenzen im Batch.
- `T`: Anzahl Tokens pro Sequenz.
- `d`: Modellbreite (`modelSize`).
- `V`: Vokabulargroesse, im neuen BPE-Lauf 4096.

Token-IDs haben die Form `[B,T]`. Nach dem Embedding ist sie `[B,T,d]`.
Die Ausgabe des Modells hat die Form `[B,T,V]`: ein Logit pro moeglichem Folgetoken.
`forward()` fuer eine einzelne Sequenz liefert `[T,V]`.

## Ein Trainingsschritt

1. `Dataset` liefert Eingabe-IDs und um ein Token verschobene Ziel-IDs.
2. `LanguageModel` berechnet Embedding, Transformer mit RoPE und Ausgabe-Logits.
3. Cross-Entropy misst den Fehler ueber alle Ziel-Tokens im Batch.
4. `backward()` berechnet die Gradienten; `AdamW::step()` aktualisiert die Parameter.
5. Die Validierung misst nur den Fehler. `Trainer` speichert bessere Staende.

Die wesentlichen Gleichungen sind:

```text
X[0] = E[IDs]
Fuer jeden Block l = 0, ..., blockCount-1:
    H = X[l] + Attention_l(Norm1_l(X[l]))
    X[l+1] = H + FeedForward_l(Norm2_l(H))
U = FinalNorm(X[blockCount])
Logits = U * OutputWeights + OutputBias
Loss = Mittelwert(-log(P(richtiges Folgetoken)))
dLogits = (Softmax(Logits) - OneHot(Ziel)) / (B*T)
```

## Den ganzen Trainingsschritt kompilieren

`compileTrainingStep` in `main.cpp` schaltet die Funktion ein (`true`) oder
auf den bisherigen Rechenweg zurueck (`false`). `model.setCompiledTraining(...)`
gibt die Einstellung an das Modell weiter. Auf der CPU bleibt der direkte
Referenzpfad aktiv.

Bei aktiviertem Schalter zeichnet MLX die Tensorrechnung einmal auf: Vorwaerts,
Cross-Entropy, Backward, Gradient-Clipping und AdamW. Fuer folgende Batches mit
denselben Formen wird dieser optimierte Graph wiederverwendet. Der erste Batch
und erstmals verwendete andere Batch-/Kontextgroessen koennen deshalb laenger dauern.

Alle Gewichte, AdamW-Speicher, die aktuellen Lernraten-/Optimizer-Skalare und
Decay-Faktoren werden bei jedem Aufruf als Tensor-Eingaben uebergeben. Nach dem
Laden eines Checkpoints wird der Graph neu aufgezeichnet, damit auch geaenderte
RMSNorm-Epsilons gelten. Der Schrittzaehler und Lernratenplan laufen weiter.
Das Checkpointformat bleibt gleich; der kompilierte Graph selbst wird nicht
in der Gewichtsdatei gespeichert.

Die Graph-Aufzeichnung benutzt eine lokale Modellkopie mit leeren Caches.
Vorherige Aktivierungen und Gewichte werden dabei nicht als versteckte
Konstanten festgehalten. `clearCache()` gibt unbenoetigte Forward-Zwischenwerte
frei. Der normale `gradients()`-Aufruf bleibt fuer die Referenztests verfuegbar.

Dateien lesen, Batches packen, den Lernratenplan verwalten, loggen und Checkpoints
speichern bleiben CPU-Aufgaben. Auch die Uebernahme der GPU-Ergebnisse erfolgt
erst nach der gemeinsamen NaN/Inf-Pruefung. Ein abgewiesener Schritt ersetzt
weder Gewichte noch AdamW-Speicher und erhoeht den Schrittzaehler nicht.

## Mixed Precision und optimierte Attention

In `main.cpp` stehen zwei weitere Schalter:

- `computePrecision`: `ComputePrecision::Float32`, `BFloat16` oder `Float16`.
- `useFastAttention`: `true` verwendet die optimierte kausale MLX-Attention.

Die Einstellungen werden einmal mit `model.setComputeOptions(...)` gesetzt.
Ein Wechsel verwirft den bisherigen Trainingsgraphen und seine Caches. Der
Standard in main.cpp ist BF16 mit optimierter Attention; die CPU-Referenz bleibt
FP32. Batchgroesse, Kontext, Lernrate und gespeicherte Modellparameter werden
dadurch nicht vergroessert oder zurueckgesetzt.

Nur grosse Matrixrechnungen verwenden die ausgewaehlte 16-Bit-Praezision.
Die Mastergewichte, gespeicherten Gradienten, AdamW-Momente, RMSNorm,
Restverbindungen und Loss bleiben FP32. FeedForward-Zwischenwerte und die
Q/K/V-Projektionen koennen in 16 Bit gespeichert werden. Das bedeutet nicht,
dass sich der gesamte Speicherbedarf halbiert.

FP16 verwendet Loss Scaling mit Faktor 128: Der Rueckwaertsgradient wird
voruebergehend vergroessert und vor Clipping/AdamW wieder in FP32 geteilt.
Dieser Faktor ist fest und wird nicht automatisch angepasst. Nichtendliche
Ergebnisse werden weiterhin vor jeder Gewichtsaktualisierung abgewiesen.
BF16 braucht dieses Scaling wegen seines groesseren Zahlenbereichs nicht.

Der schnelle Attention-Pfad benutzt `mx::fast::scaled_dot_product_attention`
und dessen MLX-VJP fuer die Rueckwaertsrechnung. Die Form ist `[B,4,T,64]`.
Die Kopfzahl steht in `headCount`; die Kopfbreite ist `modelSize/headCount`. MLX waehlt
je nach Form den unterstuetzten Kernel oder seinen Referenzpfad. Fuer den
Trainings-Forward wird auch das fuer Backward benoetigte Logsumexp erzeugt.
Ein Null-VJP dient nur zur Aufzeichnung; sein unbenoetigter Backward wird
nicht ausgewertet. Im kompilierten Trainingsgraphen kann MLX gemeinsame
Forward-Ausdruecke der spaeteren VJP-Aufzeichnung zusammenfassen.

Die Checkpoints enthalten weiterhin ausschliesslich FP32-Parameter und
FP32-AdamW-Zustaende. PHENEX_GPU_3-Checkpoints bleiben auch mit einem
anderen Rechenmodus verwendbar; alte Architekturen brauchen ihren bisherigen Code. Die Moduswahl ist eine Laufzeiteinstellung in main.cpp
und wird nicht als Bestandteil der Modellarchitektur gespeichert.

## Kontextgroesse

Der Kontext umfasst im neuen Lauf 256 BPE-Tokens und damit meist mehr als 256 Bytes. Die optimierte Attention
berechnet dieselbe kausale Attention; sie senkt den Loss nicht von selbst.
Mehr Kontext kann mehr hilfreiche Vorgeschichte liefern, garantiert bei einem
begrenzt grossen und trainierten Modell aber keinen bestimmten Loss-Gewinn.

256 auf 512 Tokens vervierfacht die Zahl der Attention-Paare pro Sequenz;
der FeedForward-Aufwand pro Sequenz verdoppelt sich. Das ist keine Aussage,
dass eine ganze Epoche viermal so lange dauert. Optimierte Attention spart
Zwischenspeicher, beseitigt aber nicht den quadratischen Rechenaufwand.

RoPE besitzt keine lernbare Positionstabelle. Ein groesserer Kontext braucht
aber weiterhin entsprechendes Training und mehr Speicher/Rechenzeit. Die aktuelle
Checkpoint-Pruefung verlangt unveraendertes maxLength; nur den Kontextwert zu
aendern macht aus einem trainierten Modell kein zuverlaessiges Langkontextmodell.

## Warum das weiter auf der GPU laeuft

`Tensor` ist ein `mlx::core::array`. `matmul`, `mean`, `softmax` und die anderen
MLX-Operationen verarbeiten ganze Tensoren. Die Zwischenschritte haben jetzt eigene
Namen; das kopiert keine Matrizen zur CPU. MLX merkt sich Berechnungen zunaechst
und fuehrt sie bei `eval()`, `item()` oder einem anderen benoetigten Ergebnis aus.

`DeviceScope` waehlt fuer die jeweilige Funktion die GPU. CPU-Listen bleiben fuer
Dateien, Token-IDs und die Ablaufsteuerung sinnvoll. Die CPU/GPU-Vergleichstests
verwenden denselben Modellcode mit einem anderen Geraet.

`last...` speichert Werte des letzten `forward()` fuer `backward()`.
`Parameter.value` ist der Gewichtstensor, `gradient` sein Gradient und `m`/`v`
sind die beiden AdamW-Speicher. `zeroGrad()` setzt nur die Gradienten zurueck.

## Starten und Speichern

Oeffne `../PhenexAi.xcodeproj` und waehle das bisherige Scheme
`C++_NeuralNetwork`. Dieses baut jetzt den GPU-Code aus Train. Die separaten
GPU-Tests und die Build-Anleitung sind in `../GPU_START.md` beschrieben.

Native Checkpoints enthalten bei einem Trainingslauf auch den AdamW-Zustand.
Das neue Format PHENEX_GPU_3 speichert Kopfzahl, RoPE-Basis 10000,
RMSNorm/SwiGLU, Blockzahl und alle Gewichte. Alte PHENEX_GPU_1/2- und
CPU-Textcheckpoints passen nicht zur neuen Architektur und werden vor jeder
Zustandsaenderung abgewiesen. Der neue Pfad schuetzt vorhandene Modelle.
Die MLX-Bibliothek
liegt getrennt unter `../External/mlx`; dort musst du fuer das Modell nichts aendern.

## Transformerbloecke und Lernrate

blockCount in main.cpp legt die Anzahl fest. Aktuell sind es acht Bloecke mit
Kontext 256, Modellbreite 256 und FeedForward-Breite 1280: 12.067.072 Parameter mit dem neuen 4096er-Vokabular.
Jeder Block hat eigene Gewichte und Caches. Vorwaerts werden die Bloecke von
vorne nach hinten durchlaufen, rueckwaerts in umgekehrter Reihenfolge.

Trainer::setLearningRateSchedule aktiviert einen einfachen linearen Warmup
mit anschliessender linearer Absenkung. Vor jedem Trainingsbatch wird die
Lernrate aus optimizer.stepCount() berechnet und ueber setLearningRate gesetzt.
Der Plan wird weder am Epochenanfang noch nach dem Laden auf null gesetzt.
Die aktuelle Lernrate steht neben dem Trainingsfehler in der Ausgabe.

Die Einstellungen stehen zusammen in main.cpp:
useLearningRateSchedule, learningRate (Hoechstwert), minimumLearningRate,
warmupLearningRateSteps und decayLearningRateSteps. Ohne aktivierten Plan
arbeitet der Trainer mit einer konstanten Lernrate. Beim Fortsetzen die
Planeinstellungen beibehalten; der Checkpoint enthaelt den Schrittzaehler,
aktuelle Lernrate und AdamW-Speicher. ../Data/TRAINING.md beschreibt den Ablauf.

Fuer einen neuen Lauf shouldTrain = true, continueTraining = false und einen
neuen modelPath verwenden. Fuer eine Fortsetzung continueTraining = true.
Checkpoint-Dateien mit falscher Blockzahl oder Kontextgroesse werden abgelehnt.
Das alte CPU-Textformat unterstuetzt weiterhin nur ein Ein-Block-Modell.

## Neue Architektur: Multi-Head, SwiGLU, RMSNorm, RoPE

Die Standardwerte in main.cpp sind acht Bloecke, vier Koepfe, Breite 256,
FF-Breite 1280, Kontext 256, BPE-Vokabular 4096 und Batch 64.
Damit hat das Modell **12.067.072 Parameter**. Die FF-Breite bleibt erhalten;
SwiGLUs zusaetzliche Projektion und Attention/Wo vergroessern den Aufwand.
Die bisherigen Tokenizer- und Token-Cachedateien koennen wiederverwendet werden.
shouldTrain=true und continueTraining=false starten ein neues Modell.
Alte Modellgewichte/AdamW-Momente koennen dafuer nicht weiterverwendet werden.

```text
RMSNorm(x) = gamma * x / sqrt(mean(x*x) + epsilon)
G = X * Wgate
U = X * Wup
SwiGLU(X) = (G * sigmoid(G) * U) * Wdown

Q = split_heads(X * Wq); K = split_heads(X * Wk); V = split_heads(X * Wv)
Qrot = RoPE(Q); Krot = RoPE(K)
Head_h = softmax(Qrot_h * Krot_h^T / sqrt(headSize) + causal_mask) * V_h
Attention(X) = concat_heads(Head_h) * Wo
```

SwiGLU ist biasfrei. RMSNorm lernt Gamma, keinen Beta-Verschiebungsvektor.
RoPE dreht pro Kopf zwei Haelften paarweise. Fuer Paar i gilt
winkel(t,i)=t*10000^(-2*i/headSize). backward dreht mit negativem Winkel.
Die Kopfbreite muss gerade sein, modelSize muss durch headCount teilbar sein.
Die Sequenzposition startet fuer jedes Trainingsfenster bei null.
RoPE-Verschiebungen aller Positionen eines Fensters erhalten relative Abstaende.

Alle grossen Rechnungen bleiben MLX-Tensoroperationen auf der GPU. RMSNorm,
SiLU/Gating, RoPE-Winkel und Loss werden in FP32 berechnet; die Matrixprodukte
nutzen BF16. MLX-Attention und kompilierter Trainingsschritt bleiben aktiv.
Die Tests vergleichen Forward und Backward mit unabhaengigem MLX-RoPE,
RMSNorm und automatischer Ableitung, pruefen alle Parametergruppen numerisch,
Zukunftsmaskierung, vier Koepfe, FP32/BF16/FP16 und Checkpoint-Fortsetzung.
Eine bessere Architektur garantiert allein noch keinen zusammenhaengenden Text;
dafuer sind Training, Daten und Validierung entscheidend.
