# Phenex German Mix 1GB v1

Deutschsprachiger Trainingsmix aus neun Quellen. Die Textdateien enthalten
bereinigte Originaltexte und Ausschnitte; keine synthetisch erzeugten Fuelltexte.
Groessen verwenden dezimale MB/GB, also 1 GB = 1.000.000.000 Bytes.

| Quelle | Training, MB | Typ |
| --- | ---: | --- |
| [Wikipedia](https://zenodo.org/records/14748605) | 430.00 | Enzyklopaedische Sachtexte |
| [DiBiLit](https://github.com/deutschestextarchiv/DiBiLit-Korpus) | 350.00 | Literarische Werke und Erzaehlungen |
| [Directory of Open Access Books](https://www.doabooks.org) | 50.00 | Offen lizenzierte Fachbuecher |
| [Wikibooks](https://zenodo.org/records/14748586) | 40.00 | Lehrbuecher und Erklaertexte |
| [DiBiPhil](https://github.com/deutschestextarchiv/DiBiPhil) | 40.00 | Philosophische Werke |
| [Wikivoyage](https://zenodo.org/records/14748553) | 40.00 | Reise- und Ortsbeschreibungen |
| [German Political Speeches](https://zenodo.org/records/3611246) | 20.00 | Reden |
| [Wikinews](https://de.wikinews.org) | 20.00 | Nachrichten |
| [Wikiversity](https://de.wikiversity.org) | 10.00 | Bildungstexte |

Training: 999,999,658 Bytes, 97,730 Quell-Dokumentgruppen.
Validierung: 19,999,761 Bytes, 2,180 Quell-Dokumentgruppen.

## Herkunft und Lizenzen

Datengrundlage: CORAL NLP, [German Commons](https://huggingface.co/datasets/coral-nlp/german-commons), Version 1.1 vom 13. November 2026.
Festgehaltene Dataset-Revision: `8debb79c07b3d4ee60c9e964860d32c4ecf6a3d2`.
Die Zusammenstellung und Metadaten der Quelle sind unter [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/) veroeffentlicht. Jeder Text behaelt seine eigene, im Quelldatensatz angegebene Lizenz. Es werden nur Dokumente mit freigegebenen CC-BY-, CC-BY-SA-, CC0- oder Public-Domain-Kennzeichnungen angenommen; die tatsaechlich gewaehlten Lizenzanteile stehen in manifest.json.
Bei DiBiLit und DiBiPhil handelt es sich um Editionen historischer, gemeinfreier Werke; die Korpora tragen CC BY-SA 4.0. Die Fachbuecher stammen ausschliesslich aus offen lizenzierten Datensaetzen. Oeffentliche Zugaenglichkeit allein war kein Auswahlkriterium.

`sources.jsonl.gz` nennt fuer jeden Textausschnitt Quelle, Original-ID, Dataset-Revision, Quelldatei und Zeile, Lizenz, Herkunftshinweis sowie Bytebereich und Pruefsumme im fertigen Split. Die Original-IDs enthalten, soweit vom Korpus bereitgestellt, direkte Quellen-URLs. Weitere Originalsammlungen sind oben verlinkt. Die in den Texten genannten Autorinnen und Autoren und die jeweiligen Quellbeitragenden sind die Urheber der Originaltexte. Lizenz- und Quellenangaben bei einer Weitergabe beibehalten.
Die Original-Datensatzkarte ist als SOURCE_DATASET_CARD.md beigelegt. source-downloads.json dokumentiert die heruntergeladenen Quelldateien und SHA256-Pruefsummen.

## Aufbereitung und Pruefung

- Bereits vorgefilterte Originaltexte aus German Commons verwendet; keine grosse Websammlung ungeprueft uebernommen.
- OCR- und Perplexity-Scores quellenabhaengig gefiltert. OCR-Grenze 95 bei den Buchquellen, 90 bei digital entstandenen Wiki-Quellen; fuer Reden 95. Diese Scores sind Auswahlhilfen und keine manuelle Qualitaetsbewertung. Die Quell-Perplexity ist nicht der Loss von Phenex.
- Deutschanteil anhand von Funktionswoertern in gleichmaessig verteilten Dokumentausschnitten geprueft.
- Unicode NFC und Zeilenumbrueche vereinheitlicht; weiche Trennzeichen, offensichtliche Markup-Fragmente, Tabellenzeilen, Link- und Kontaktzeilen und bestimmte Metadaten entfernt.
- Dokumente mit zu wenig Fliesstext verworfen; brauchbare Dialogzeilen der Buchtexte erhalten.
- Exakte normalisierte Absatz-Dubletten quellenuebergreifend entfernt. Keine Wiederholung zum Auffuellen der Dateigroesse.
- Quell-Dokumente beziehungsweise erkennbare Werkgruppen als Einheit einem Split zugeordnet; danach zusammenhaengende Ausschnitte gebildet. Diese Ausschnitte erst am Ende gemischt.
- Seitenweise Wikisource-Texte wurden fuer den finalen Mix nicht verwendet, weil die bereitgestellten IDs kein durchgaengiges Gruppieren nach vollstaendigen Werken erlauben.
- Unabhaengig 1,983,572 Trainingsabsaetze gegen 42,033 Validierungsabsaetze geprueft: keine gleichen normalisierten Absaetze und keine gemeinsamen Quell-Dokumentgruppen.
- 544 Ausschnitte mit den Quellen-Metadaten abgeglichen; vollstaendige Datei-Pruefsummen und striktes UTF-8 geprueft. Details: audit.json.

Der Mix ist automatisch gefiltert und stichprobenartig geprueft, nicht vollstaendig von Menschen redigiert. Verwandte Texte, andere Ausgaben desselben Werks oder Paraphrasen koennen trotz der Dublettenpruefung aehnlich bleiben. Historische Buecher behalten ihre historische Sprache und Rechtschreibung. Der Datensatz ist Sprachtrainingsmaterial, kein geprueftes aktuelles Wissensarchiv.

## Verwendung in Phenex

Der Byte-Tokenizer kann training.txt und validation.txt unveraendert lesen. Dataset.h speichert die IDs jetzt mit einem Byte pro Token und liest ohne eine zweite Textkopie. Ein isolierter Ladeversuch mit der vollstaendigen Trainingsdatei erreichte rund 1.002 MB maximalen Prozessspeicher. Das Modell, GPU-Aktivierungen, System und andere Programme brauchen weiteren Speicher.
Die vorherigen Daten und Quellenangaben liegen im Unterordner backup-*. Alte Gewichtsdateien werden nicht ersetzt. Neue Trainingslaeufe verwenden einen eigenen Checkpoint. Die neuen Validierungswerte sind nicht unmittelbar mit Werten auf dem alten Wikipedia-Validierungssatz vergleichbar.
Empfohlene Einstellungen und Laufzeitrechnung: TRAINING.md.
