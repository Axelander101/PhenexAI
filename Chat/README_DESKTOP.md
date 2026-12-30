# Phenex Desktop

Die Benutzeroberflaeche ist Python/PySide6. Das Modell wird weiterhin mit
C++ und MLX auf der GPU geladen und ausgefuehrt. Es gibt keinen Browser,
keinen Webserver und keine Online-API fuer die Textgenerierung.

## Starten

Nach der Einrichtung die App **Phenex** auf dem Desktop doppelklicken.
Der erste Modellstart kann einen Moment dauern. Sobald oben „Bereit · Lokal“
steht, kannst du schreiben. Enter sendet, Shift+Enter fuegt eine neue Zeile ein.
Der blaue Pfeil wird waehrend einer Antwort zum Stop-Knopf.

- „Neuer Chat“ legt eine neue Unterhaltung an.
- Chats werden links angezeigt und lokal automatisch gespeichert.
- „Kopieren“ kopiert den reinen Antworttext.
- Die App folgt dem hellen oder dunklen Erscheinungsbild von macOS.
- Cmd+N: neuer Chat; Cmd+B: Seitenleiste; Cmd+Q: beenden.

Die vorherigen Nachrichten werden im Frage/Antwort-Format mitgegeben.
Dein Modell sieht dabei weiterhin nur sein eigenes begrenztes Kontextfenster.
Die Oberflaeche aendert weder Modellgewichte noch die Antwortqualitaet.

## Lokale Dateien

Chatverlauf:
`~/Library/Application Support/Phenex/chats.json`

Diagnoseausgaben der Desktop-App:
`~/Library/Logs/Phenex/app.log`

Modell und Tokenizer sind standardmaessig dieselben wie in Chat/main.cpp:
- `Weights/phenex_Vaocab8192_optimized.safetensors`
- `Tokenizers/phenex_bpe8192.txt`

Das Backend liest die Architektur aus dem PHENEX_GPU_3-Checkpoint und prueft
die Tokenizer-Kennung. Es werden keine Trainingsdateien benoetigt und keine
Gewichte oder Tokenizerdateien veraendert.

Andere Pfade koennen beim direkten Start uebergeben werden:

```bash
Chat/.venv/bin/python Chat/app.py --model Weights/dein_modell.safetensors --tokenizer Tokenizers/dein_tokenizer.txt
```

## Einrichtung wiederholen

Im PhenexAi-Projektordner:

```bash
python3 Chat/setup_desktop.py
```

Das erstellt eine eigene Python-Umgebung, installiert Qt-Essentials, baut
den C++-Backend-Target und erzeugt `dist/Phenex.app` samt Desktop-Verknuepfung.
Die App nutzt den Projektordner und diese Python-Umgebung. Sie ist eine lokale
Entwicklungs-App; sie laesst sich nicht allein durch Kopieren der .app auf einen
anderen Mac uebertragen. Nach Verschieben des Projekts die Einrichtung erneut
starten. Der vorhandene Trainings- und Terminalcode bleibt erhalten.

## Deinen pixeligen Phoenix einsetzen

Das vorlaeufige App-Icon ist ein blaues P. Ersetze spaeter
`Chat/assets/icon.png` durch dein eigenes quadratisches PNG mit transparentem
Hintergrund, idealerweise in hoher Aufloesung oder sauber hochskaliert.
Danach das App-Buendel aktualisieren:

```bash
Chat/.venv/bin/python Chat/make_app.py --desktop
```

## Code verstehen und gestalten

| Datei | Aufgabe |
| --- | --- |
| `app.py` | Fenster, Seitenleiste, Chatnachrichten und Eingabe |
| `theme.py` | Helles/dunkles Design, Farben, Abstaende und Icon |
| `storage.py` | Chatdatei lesen und atomar speichern |
| `backend.py` | Asynchrone Python-Verbindung zum Modellprozess |
| `Backend.cpp` | Modell laden, GPU-Generierung, Tokenstream und Abbruch |
| `build_backend.py` | Vorhandenen CMake-/MLX-Build verwenden |
| `make_app.py` | Mac-App und Desktop-Verknuepfung erstellen |

Python startet genau einen langlebigen C++-Prozess. Der laedt das Modell
nur einmal. Alle Modelloperationen laufen in einem festen Worker-Thread.
Abbruch wird zwischen zwei Tokens geprueft. Unvollstaendige Antworten bleiben
als Teilantwort erhalten. UTF-8-Bytes werden beim Streamen korrekt zusammengesetzt.
Wenn du waehrend einer Antwort einen neuen Chat oeffnest, wird die alte Antwort
gestoppt und ihre Teilantwort im urspruenglichen Chat gespeichert.

## Oberflaechentests

Ohne Training oder Modellzugriff:

```bash
Chat/.venv/bin/python Chat/test_desktop.py
```

Die Tests verwenden isolierte temporaere Chatdateien, pruefen unter anderem
Unicode, Speichern/Laden, Kopieren, Abbruchzuordnung beim Chatwechsel und die
Enter-/Shift+Enter-Bedienung. Dein echter Chatverlauf wird nicht angefasst.

## Hintergrundtraining

Links in der App **Hintergrundtraining** öffnen. Modi, Zeitbudget, Pause und Stop sind während des Laufs verstellbar. Einzelheiten und Grenzen: [BACKGROUND_TRAINING.md](BACKGROUND_TRAINING.md).

## Bilder

Im Hintergrundtraining **Bilder + Text** wählen. Im Chat lassen sich Bilder über **＋** anhängen, sobald ein Bild-Projector trainiert wurde. Anleitung und Datenformat: [VISION.md](../Train/VISION.md).
