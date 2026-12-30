# Hintergrundtraining in Phenex

In der Desktop-App links **Hintergrundtraining** öffnen. Nach dieser Codeänderung die bereits laufende App einmal neu öffnen. Danach sind alle Moduswechsel ohne Neustart möglich.

## Bedienung

1. Quellmodell und dazugehörigen Tokenizer auswählen. Vorgabe ist das bisherige 8192er GPU-Modell.
2. Trainingstext, Validierungstext und einen eigenen Ausgabeordner prüfen.
3. Modus wählen und **Training starten / fortsetzen** drücken.
4. Modus, Aktivität und Netzteil-Regel bleiben während des Trainings verstellbar.

- **Über Nacht / volle Leistung:** bis zu 100 % Zeitbudget.
- **Im Hintergrund:** beginnt bei 10 %, über den Regler auf 10–100 % einstellbar.
- **Automatisch:** beginnt bei 10 %, erhöht im normalen Wärmezustand alle 5 Sekunden um 10 Prozentpunkte, bis zur gewählten Obergrenze.
- **Pausieren:** hält den aktuellen Zustand im Speicher; Weitertrainieren setzt ihn fort.
- **Speichern und stoppen:** schreibt den letzten vollständig aktualisierten Stand und beendet den Prozess.
- **Weitere Epochen = Bis ich stoppe:** läuft, bis du stoppst; eine Zahl begrenzt den Lauf. Bei Fortsetzung zählt eine angefangene Epoche als erste der gewählten weiteren Epochen.

Die Regelung prüft die Steuerdatei spätestens nach 250 ms, sofern gerade kein GPU-Arbeitspaket läuft. Ein laufendes Paket wird fertiggerechnet. Bei der erstmaligen Kompilierung, beim Laden/Speichern und bei der Datenaufbereitung kann die Reaktion länger dauern.

Das Training läuft als eigener C++-Prozess weiter, wenn das Chatfenster oder die App geschlossen wird. Beim erneuten Öffnen lässt es sich wieder steuern. Der Mac darf regulär schlafen; danach läuft der Prozess weiter. Es wird kein `caffeinate` verwendet. Nach einem Neustart des Macs muss **Training starten / fortsetzen** erneut angeklickt werden. Es wurde kein automatischer Login-Dienst eingerichtet.

## Wärme und Zeitbudget

Gemessen wird **Apples offizieller System-Wärmezustand**, nicht eine Temperatur in Grad Celsius. Die gemeinsame Schutzregel gilt immer, auch im Vollmodus:

| macOS-Zustand | Reaktion |
| --- | --- |
| normal | Gewähltes Zeitbudget; Automatik steigert langsam |
| erhöht (`fair`) | Höchstens 25 % |
| ernst (`serious`) | 10 % |
| kritisch oder unbekannt | Vollständige Schutzpause |

Nach einer Schutzpause muss der Zustand 30 Sekunden durchgehend normal oder erhöht sein. Bei erneut ernstem/kritischem Zustand beginnt die Frist von vorn. Die Mindestaktivität 10 % gilt nur beim aktiven Training; Schutzpause, manuelle Pause, Chatpause und fehlendes Netzteil haben Vorrang. Bei unbekannter Wärme wird vorsichtig pausiert.

Der Regler stellt ein **ungefähres Verhältnis von Rechenzeit zu Wartezeit** ein. Bei 10 % wird nach einem Paket etwa das Neunfache seiner Laufzeit gewartet. Innerhalb des Pakets kann die GPU voll ausgelastet sein. Die Anzeige ist keine gemessene GPU-Auslastung. Andere Apps können GPU und Speicher weiterhin beanspruchen; absolute Reservierungen oder durchgehend flüssige Videowiedergabe lassen sich damit nicht garantieren.

Der Controller ersetzt weder die macOS-Hardwareregelung noch garantiert er eine bestimmte Chip-/Gehäusetemperatur. Eine frei einstellbare °C-Grenze ist nicht eingebaut: dafür ist eine auf dem konkreten M4 überprüfte Sensorquelle nötig.

Standardmäßig wird nur am Netzteil trainiert. Der Prozess bekommt eine niedrigere CPU-Priorität; diese reserviert keine GPU-Kerne. Während Phenex eine Chatantwort generiert, pausiert das Hintergrundtraining zwischen den Arbeitspaketen. Beide Prozesse halten ihre Modelle im Speicher, daher bleibt der RAM-Bedarf auch in Pausen bestehen.

## Batches und Lernen

Der effektive Batch enthält **64 Beispiele**. Im Hintergrund-/Automatikmodus werden Arbeitspakete mit höchstens **8 Beispielen** gerechnet. Ihre Gradienten werden anhand der Beispielzahl gewichtet gesammelt. AdamW, Gradient Clipping und Weight Decay werden nur einmal pro Gesamtbatch angewendet. Ein Wechsel während des Sammelns ist möglich; der restliche Gesamtbatch verwendet die neue Paketgröße.

Im ungedrosselten Vollmodus kann der gesamte Batch mit 64 Beispielen durch den bisherigen kompilierten Trainingsschritt laufen. Für kleine Arbeitspakete wird ein eigener kompilierter Gradientenschritt verwendet. BF16, optimierte Attention und GPU-Berechnung bleiben aktiv. Validierung wird ebenfalls in regelbaren Arbeitspaketen gerechnet.

Der Hintergrundlauf übernimmt die im Checkpoint gespeicherten AdamW-Werte einschließlich Lernrate und Schrittzahl. Er setzt keinen neuen Lernratenplan auf; die gespeicherte Lernrate bleibt zunächst konstant. Das normale `Train/main.cpp` und sein bisheriger Lernratenplan sind davon unabhängig.

## Gespeicherte Dateien

Im gewählten Ausgabeordner:

- `latest.safetensors`: letzte Gewichte, AdamW, Epoche, vollständig verarbeitete Beispiele, Loss-Summe und Zufallszustand der Datenauswahl; regelmäßig etwa alle 5 Minuten an einer Updategrenze, nach Validierung und beim Stoppen gespeichert.
- `best.safetensors`: bester vollständig validierter Stand dieses Hintergrundlaufs, ebenfalls inklusive AdamW.
- `training.lock`: verhindert gleichzeitige Schreiber im Ausgabeordner.

Das Quellmodell wird nicht überschrieben. Vorhandenes `latest.safetensors` wird automatisch fortgesetzt. Ändern sich Datendateien oder effektive Batchgröße, wird die Fortsetzung abgelehnt; dann einen anderen Ausgabeordner verwenden. Die Datenprüfung nutzt Pfad, Dateigröße, Änderungszeit und Tokenizer-Fingerprint; die Dataset-Cacheprüfung prüft zusätzlich den Dateiinhalt.

Ein Stop mitten im gesammelten Batch verwirft dessen noch nicht angewendete Teilgradienten. Der Zufallszustand wird auf den Beginn dieses Gesamtbatches zurückgesetzt, damit diese Beispiele beim Fortsetzen wieder drankommen. Bereits angewendete Gewichtsupdates bleiben erhalten. Es gibt keinen Rücksprung zum besten Stand beim Beenden: Fortsetzen verwendet immer `latest`.

Bei einem Absturz oder hartem Ausschalten bleibt der letzte erfolgreich atomar gespeicherte Stand erhalten; Arbeit seitdem kann verloren gehen.

In `~/Library/Application Support/Phenex/`:

- `training.control`: live gewählte Modi/Schalter; atomar geschrieben.
- `training.status.json`: aktueller Status und Fortschritt.
- `training.settings.json`: verwendete Dateipfade.
- `training.log`: Ausgabe und Fehlermeldungen des C++-Prozesses.

Ungültige oder fehlende Steuerdateien führen zur Pause. Ein zweiter Hintergrundprozess mit derselben Steuerdatei oder demselben Ausgabeordner wird abgelehnt.

## Dateien im Code

| Datei | Aufgabe |
| --- | --- |
| `Chat/training.py` | Trainingsfenster, Live-Steuerdatei, separaten Prozess starten und wiederfinden |
| `Train/TrainingControl.h/.cpp` | Zeitbudget, Moduswechsel, Pausen, Temperaturpolitik, Status |
| `Train/Thermal.mm` | macOS-Wärmezustand und Netzteil über Foundation/IOKit abfragen |
| `Train/BackgroundMain.cpp` | Gespeichertes GPU-Modell/Tokenizer laden und Hintergrundlauf starten |
| `Train/BackgroundTrainer.cpp` | Trainingsschleife, gedrosselte Validierung, Checkpoints, Fortsetzungsfortschritt |
| `Train/LanguageModel.h/.cpp` | Kompilierte Mikrobatches und gewichtete Gradientensammlung |
| `Train/Dataset.h/.cpp` | Zufallszustand sichern und wiederherstellen |
| `Train/BackgroundTests.cpp` | Wärme-Regelung simulieren und GPU-Akkumulation gegen Gesamtbatch prüfen |

Bauen: `Chat/.venv/bin/python Chat/build_backend.py`. Das bestehende Desktop-App-Bundle startet die aktualisierten Python-Dateien; erneutes Verpacken ist nicht erforderlich.
