# FFHQ-Embeddingvergleich für das Poster

Stand: 13.12.2026. Einstieg für die ursprünglichen vier Varianten:
[retrieval_legacy_comparison_colab.ipynb](notebooks/retrieval_legacy_comparison_colab.ipynb).
Zusätzliches HF-CLIP/SigLIP2-Experiment:
[retrieval_comparison_colab.ipynb](notebooks/retrieval_comparison_colab.ipynb).

## Schneller Vergleich mit 1.000 oder 2.000 Bildern

Aktueller Notebook-Standard: **GALLERY_SIZE=2000**, **SEED=42**. Für einen kleineren ersten Vergleich auf `1000` setzen und die Einstellungszelle ausführen. Für den gesamten Bestand `GALLERY_SIZE=None`. Beide Notebooks müssen dieselbe Größe, denselben Seed und denselben automatisch bestimmten Ausgabeordner verwenden.

Die Teilmenge wird ausschließlich aus der bereits eingefrorenen Galerie der 13.163 akzeptierten Bilder gezogen. Die Auswahl erfolgt über eine feste, mit Seed gebildete SHA-256-Reihenfolge der IDs und Bildhashes, unabhängig von Prompts und Ergebnissen. Ein 1.000er-Sample ist bei gleichem Seed eine Teilmenge des 2.000er-Samples. Keine Auswahl nach gewünschten Merkmalen, keine Zusicherung einer ausgewogenen Verteilung seltener Merkmale. Nachträglich keine Bilder zur Verbesserung der Ergebnisse austauschen.

```python
GALLERY_SIZE=2000  # oder 1000
SEED=42
```

Die Notebookzelle bildet daraus z.B. `cache/evaluation/embedding-poster-sample-2000-seed-42/`. `gallery/manifest.json` und `gallery.csv` halten die tatsächlichen Such-IDs fest; das Manifest speichert auch Seed, Größe und Fingerprint des akzeptierten Ausgangsbestands. Die alten Vollbestands-Ergebnisse werden nicht überschrieben. **EXPECTED_ACCEPTED_COUNT=13163 und EXPECTED_SOURCE_COUNT=70000 bleiben unverändert**, weil sie den Ausgangsbestand prüfen, nicht die Stichprobe. `FULL_GALLERY_DIR` zeigt auf den bereits vorhandenen Vollbestands-Snapshot; so wird nicht erneut der gesamte Drive-Bildbestand aufgelistet. Es werden nur die ausgewählten Bilder geprüft/eingebettet, kein neuer physischer Bilderordner angelegt und nicht neu gefiltert.

Vorhandene passende Vektoren aus dem Vollbestands-Versuch werden anhand identischer Modell-/Preprocessing-Identität und Bildhash wiederverwendet, auch aus bereits gespeicherten Batches eines unterbrochenen Indexaufbaus. Modellgewichte müssen weiterhin einmal vorhanden sein oder bewusst heruntergeladen werden. Die Teilmenge verkürzt Bild-Encoding und Kandidatensuche, nicht den ersten Gewichtsdownload oder das Modellladen; für FLIP-ITM bleibt der Kandidatenpool maximal 256 pro Prompt. Keine feste Laufzeitbeschleunigung versprochen.

Die manuelle Bewertung bleibt gleich: zehn Prompts, Top 5, gemeinsame Blind-CSV für alle sechs Varianten. Die Resultate und Posterbeschriftungen nennen die tatsächliche Suchgalerie (1.000/2.000), die Textauswertung zusätzlich den Seed und den Ausgangsbestand. Aussagen gelten zunächst für diese explorative Teilgalerie, nicht automatisch für alle 13.163 Bilder. Bewertungen verschiedener Galerien werden nicht vermischt.

## Aktueller Vollbestand: 13.163 akzeptierte aus 70.000 Bildern

Der vollständige Filterbestand ist die gemeinsame Ausgangsbasis, **kein einzelner Teilordner**. Für den Vollvergleich `GALLERY_SIZE=None` wählen; der aktuelle Standard nutzt die oben beschriebene 2.000er-Stichprobe. Die Zahlen des Drive-Bestands werden beim Start in Colab geprüft:

```python
PROJECT_FOLDER='/content/drive/MyDrive/Composite-Sketching/ffhq-shared'
IMAGE_FOLDER='/content/drive/MyDrive/ffhq-dataset/images1024x1024'
FILTER_MANIFEST=PROJECT_FOLDER+'/cache/ffhq/manifest.json'
OUTPUT_DIR=PROJECT_FOLDER+'/cache/evaluation/embedding-poster-accepted-13163'
BATCH='all'
EXPECTED_ACCEPTED_COUNT=13163
EXPECTED_SOURCE_COUNT=70000
```

Die Ausgabe muss `Batch: all | Galerie: 13163 akzeptierte Bilder` und `Geprüfter Ausgangsbestand: 70000` bestätigen. Bei Abweichung stoppt das Notebook vor dem Modellladen und speichert keine versehentlich kleinere Galerie. Fehlende Filterentscheidungen in irgendeinem Teilordner verhindern den Vollvergleich. Der neue Ausgabeordner bewahrt frühere Teilordner-Versuche. `EMBEDDING_BATCH_SIZE=4` bedeutet vier gleichzeitig verarbeitete Bilder, alle 13.163 werden eingebettet. Filterung und Bildkopien sind nicht erforderlich.

**Eigene Richtlinien:** vor dem ersten Modelllauf als Text in `RATING_GUIDELINES` eintragen, beispielsweise mehrzeilig zwischen dreifachen Anführungszeichen. Die tatsächlichen eigenen Richtlinien wurden in dieser Unterhaltung noch nicht übermittelt. Der Eintrag wird mit den Prompts in `protocol.json` eingefroren und in `blind/tasks.json` und `blind/ANLEITUNG.txt` exportiert. Anker für die vier Attributurteile und die Ja/Nein-Gesamtbrauchbarkeit für sämtliche Modelle einheitlich verwenden. Nachträgliche Änderungen erfordern einen neuen Versuch; keine Kriterien an sichtbare Modellergebnisse anpassen. Andere Bewertungsskalen müssen ausdrücklich abgebildet werden und werden nicht automatisch als gleichwertig interpretiert.

Zuerst die Treffer aller gewünschten Modelle sammeln, danach blind bewerten. Legacy-Notebook: CLIP, FaRL, FLIP und FLIP + ITM. Modernes Notebook in frischer Laufzeit: HF CLIP und SigLIP2, mit exakt denselben Pfaden und Richtlinien. Für einen gemeinsamen Sechs-Varianten-Vergleich beim abschließenden Auswerten explizit setzen:

```python
EVALUATION_MODELS=['clip','farl','flip','flip_itm','hf-clip','siglip2']
```

Bei vier Varianten und zehn Prompts sind maximal 200 Bild/Prompt-Paare zu bewerten, bei sechs maximal 300; identische Bilder innerhalb eines Prompts werden nur einmal bewertet. Nicht alle 13.163 Galeriebilder manuell bewerten. Nach dem Ausfüllen derselben Blind-CSV den Abschnitt „Ergebnisse auswerten“ ausführen. Modellnamen/Ränge bis dahin verborgen halten. Die erste Embedding-Berechnung und FLIP-ITM-Re-Ranking können deutlich länger als spätere Suchanfragen dauern.

**Google Tabellen und ZIP-Download:** Eine daneben entstandene `annotations.gsheet` ist ein Google-Dokumentverweis und kann über den Drive-Mount mit `OSError: [Errno 95] Operation not supported` scheitern. Die Downloadzellen lassen solche Google-Verweise aus; normale CSVs, Bilder und PDFs werden vollständig exportiert. Fehler beim Lesen echter Dateien werden weiterhin gemeldet. Die Verweise selbst werden nicht gelöscht. Falls du Bewertungen in Google Tabellen bearbeitest: dort als **CSV** herunterladen und wieder als `blind/annotations.csv` auf Drive ablegen; die Auswertung liest ausschließlich diese CSV. Der ZIP-Download ersetzt keine Rückübertragung deiner Tabellenänderungen. Für einen reinen Downloadfehler müssen keine Embeddings neu berechnet werden.

**Leere Bewertungs-ZIPs:** Bei fehlgeschlagenen/gesperrten Modellläufen gibt es keine Bilder zu bewerten. `prepare_review()` stoppt jetzt vor einem leeren Bewertungspaket und zeigt die konkreten Modellfehler aus `last-run-status.json`. Die Downloadzelle prüft zusätzlich vorhandene Aufgaben, Einzelbilder und CSV-Zuordnungen. Ältere leere ZIPs sind keine gültigen Bewertungsunterlagen. In den am 13.12.2026 im Repo bereitgestellten `blind-review.zip` und `blind-review (1).zip` waren jeweils 0 Aufgaben und 0 CSV-Bewertungszeilen; beide Ergebnis-ZIPs bestätigen die richtige Galerie (13.163/70.000), aber alle sechs Varianten sind wegen fehlender Gewichte bei ausgeschalteten Downloads blockiert. Dafür in der jeweiligen passenden Colab-Laufzeit bewusst `ALLOW_MODEL_DOWNLOAD=True` ausführen und die Modellzelle unter „Treffer erzeugen“ wiederholen. Die Filterung bleibt erhalten; Modelle müssen erst tatsächlich Treffer liefern. Die technischen Smoke-Test-Dateien ersetzen keine Modellergebnisse.

## Numerische Bewertungen und Teilauswertung

Die Spalte `rating` akzeptiert neben den Textwerten auch **2 = erfüllt**, **1 = teilweise erfüllt**, **0 = nicht erfüllt** und **NB = nicht beurteilbar**. Der aktualisierte Import normalisiert diese Werte ausschließlich im Arbeitsspeicher auf die bisherige Skala 1/0.5/0; NB bleibt unbekannt und wird aus Attributmittelwerten ausgeschlossen. Die Original-CSV wird beim Auswerten nicht umgeschrieben. Leere Felder bleiben fehlende Bewertungen, also ausdrücklich nicht 0 oder NB. `usable` bleibt ein Ja/Nein-Gesamturteil pro Bild und Prompt, kein numerisches Attributurteil. Die Zuordnung wird in den Metriken protokolliert.

Bereits ausgefüllte CSV als UTF-8 unter dem im Notebook ausgegebenen Pfad `EXPERIMENT/blind/annotations.csv` speichern (vorher eigene Kopie sichern). Für diese Skala das aktualisierte Notebook verwenden: Einrichtung und Definition von Galerie/Protokoll mit unveränderten Versuchseinstellungen laden, `RUN_MODELS=False` lassen und den Abschnitt „Ergebnisse auswerten“ ausführen. Keine neuen Modellläufe nötig. Nur bei allen ausgewählten Modellen vollständig bewertete Prompts zählen. Die Ausgabe `Gemeinsame Prompts` nennt die tatsächlich verwendete Teilmenge; fehlende Bewertungen werden nicht durch Nullwerte ersetzt. Anschließend die Ergebnis-ZIP neu exportieren. Der alte Import lehnt numerische Werte ab; eine bereits geöffnete alte Colab-Datei aktualisiert sich nicht automatisch.

## Anleitung in Colab

1. Das Legacy-Notebook in einer **frischen Python-3.12-GPU-Laufzeit** öffnen. Oben `PROJECT_FOLDER`, `IMAGE_FOLDER`, `FILTER_MANIFEST`, `OUTPUT_DIR` und `MODEL_CACHE_ROOT` anpassen. `IMAGE_FOLDER` ist der vorhandene FFHQ-Root über `05000/`, `06000/` usw., auch eine Drive-Verknüpfung zum freigegebenen Bestand. Originalbilder werden gelesen, nicht kopiert. Ergebnisse und Modellcache auf dem eigenen Drive ablegen; ausreichend Speicher einplanen.
2. Einstellungen, Einrichtung und **Treffer erzeugen** ausführen. Nach dem einmaligen automatischen Installationsneustart „Alle ausführen“. Standard ist jetzt `BATCH='all'` für den Vollbestand mit den erwarteten Anzahlen oben. Optional wählt `BATCH='auto'` den lexikografisch ersten derzeit vollständig gefilterten Unterordner mit mindestens fünf akzeptierten Bildern; dafür beide erwarteten Anzahlen bewusst auf `None` setzen. Bereits gespeicherte Galerie bleibt unverändert. Für einen neuen Vergleich neuen `OUTPUT_DIR` wählen.
3. Die Cacheübersicht prüfen. `ALLOW_MODEL_DOWNLOAD=False` verwendet vorhandene Gewichte und protokolliert fehlende Assets pro Modell. **Nur für den bewusst gewünschten ersten Download in Colab** auf `True` ändern und die Modellzelle wiederholen. Die Modelle werden nacheinander geladen; FLIP und FLIP + ITM teilen ihre Bildvektoren. Ein fehlgeschlagenes Modell hält die unabhängigen Modelle nicht auf. Batchgröße 4 ist kein Bestandslimit.
4. **Treffer bewerten:** ausschließlich `blind/` ansehen. Kontaktbögen/Einzelbilder und `annotations.csv` herunterladen oder auf Drive bearbeiten. Jede Attributzeile mit `erfüllt`, `teilweise erfüllt`, `nicht erfüllt` oder `nicht beurteilbar` ausfüllen. `usable` mindestens einmal pro Bild mit `ja`/`nein`, optionale Begründung in `reason`. Die Datei mit UTF-8 und unveränderten IDs/Spalten am selben Pfad speichern. Bestehende Eingaben bleiben bei erneutem Lauf erhalten; neue Modelle ergänzen Aufgaben und bewahren bestehende Kontaktbogenpositionen. Die Reihenfolge ist beim ursprünglichen Export mit Seed 42 gemischt.
5. **Ergebnisse auswerten** ausführen. `EVALUATION_MODELS` bestimmt ausdrücklich, welche Modelle verglichen werden. Ein fehlendes Modell wird nicht automatisch ausgeschlossen. Hit@5/P@5 verwenden nur die gemeinsamen vollständig bewerteten Prompts, einschließlich Attributen und Gesamtbrauchbarkeit. Bei bewusstem Teilvergleich diese Liste ändern und die Auswertungszellen wiederholen. Ohne gemeinsame echte Bewertungen gibt es keine Hit@5-Grafik.

Die technischen Kontrollbewertungen unter `technical-smoke/` niemals in `blind/annotations.csv` übernehmen. Der Smoke-Test prüft die technische Zuordnung; er bewertet keine Modellgüte.

`SEARCH_LANGUAGE='de'` ist der Hauptvergleich. Die produktive `StartingFaces.search()` gibt Deutsch unverändert an den Encoder weiter. Englisch ist optional unter `en/`, mit einer festen menschlichen Übersetzung je Prompt für alle Modelle, auf derselben Galerie. Keine modellabhängigen Prompt-Ensembles oder geometrischen Zusatzscores im Poster-Hauptvergleich.

## Vorhandener Stand und genaue Modelle

Vorher vorhanden waren der Retrieval-Service (`notebooks/face_retrieval_experiments.ipynb`), Checkpointadapter, contentgebundene Embedding-Caches, die größere experimentelle Retrievalmatrix, Top-5-Bildraster sowie HTML-Attributbewertung und separate Relevanzmetriken. Der Service führte die vier Schlüssel `clip`, `farl`, `flip`, `flip_itm`. Das belegt die vorgesehenen Varianten, **keinen erfolgreich abgeschlossenen Vier-Modell-Test**. Die überprüfte Datei `evaluation/results/retrieval/results.json` enthält keine Treffer und nennt einen fehlenden Index. Bisherige Ergebnisse bleiben unverändert.

| Variante | Checkpoint / Revision aus dem Repository | Preprocessing und Ranking |
|---|---|---|
| CLIP | OpenAI `ViT-B-32.pt`; SHA-256 `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af` | Offizielles CLIP ViT-B/32: RGB, bikubisch 224, CenterCrop, CLIP-Normalisierung; Tokenizer 77 ohne stilles Abschneiden; L2/Cosinus |
| FaRL | `FaRL-Base-Patch16-LAIONFace20M-ep16.pth`, Release `pretrained_weights`; zuvor keine unveränderliche Datei-Prüfsumme festgelegt; tatsächliche SHA-256 wird beim Laden gespeichert | FaceCLIP ViT-B/16, RGB, bikubisch 224/CenterCrop/CLIP-Normalisierung, CLIP-Tokenizer; L2/Cosinus |
| FLIP | `OpenFace-CQUPT/FLIP/ckpt/FLIP-base.pth`, HF-Commit `a699427d1ea8bcfdd6c6a10cee90b711cb1f41ad` | RGB, bikubisch **Resize(224,224)**, CLIP-Normalisierung; BERT max. 65 Tokens mit Trunkierung gemäß Adapter; 256-D-Projektion, L2/Cosinus |
| FLIP + ITM | **Derselbe** FLIP-Checkpoint und Commit | Zuerst Cosinus; Top 256 Kandidaten anschließend Cosinus + positiver ITM-Logit; zusätzliches Bildlesen/Encoding im Re-Ranking |

CLIP/FaRL-Code: OpenAI-CLIP-Commit `a1d071733d7111c9c014f024669f959182114e33`. FLIP-BERT-Tokenizer: `bert-base-uncased`, Revision `86b5e0934494bd15c9632b12f734a8a67f723594`. Tatsächliche Gewichts-/Quellcode-Hashes und Preprocessing werden mit jedem Lauf abgelegt. FLIP + ITM ist eine Scoringvariante, kein viertes unabhängig vortrainiertes Modell.

Zusätzliche Adapter: `openai/clip-vit-base-patch32` und `google/siglip2-base-patch16-224`. Im bisherigen Repo waren ihre HF-Revisionen nicht vorab gepinnt. Der tatsächliche aufgelöste Commit sowie Processor-/Tokenizer-Konfiguration werden beim Laden gespeichert und bei Fortsetzung geprüft; im `CHECKPOINTS`-Eintrag lässt sich explizit ein Commit setzen. HF-AutoProcessor verwendet das Checkpoint-Preprocessing; normalisierte Text-/Bildfeatures werden per Cosinus verglichen. Original-CLIP und HF-CLIP sind getrennte Adapterbedingungen.

Primärquellen: [offizieller gepinnter CLIP-Code](https://github.com/openai/CLIP/blob/a1d071733d7111c9c014f024669f959182114e33/clip/clip.py), [FaRL und FaceCLIP](https://github.com/FacePerceiver/FaRL), [FLIP-Checkpointrevision](https://huggingface.co/OpenFace-CQUPT/FLIP/tree/a699427d1ea8bcfdd6c6a10cee90b711cb1f41ad).

**FaRL-Ladefix (Adapterversion 2):** Der ep16-Checkpoint enthält zusätzlich einen Masked-Image-Decoder (`visual.lm_transformer`, `mask_token`, `ln_lm`, `lm_head`). OpenAI-CLIPs `build_model()` zählt auch dessen Attention als Bildschicht und erzeugt dadurch irrtümlich einen 13. Block; das erklärt die gemeldeten fehlenden `visual.transformer.resblocks.12.*`- und unerwarteten Decoder-Schlüssel. Der Adapter baut jetzt ausdrücklich die offizielle FaceCLIP-ViT-B/16-Architektur (12 Bild-/12 Textschichten) auf und lädt sämtliche erforderlichen Inferenzparameter mit Formprüfung und `strict=True`. Zusätzliche Trainingsparameter werden nicht in die Inferenz übernommen. Keine fehlenden Inferenzparameter werden durch Zufallsgewichte ersetzt. Dafür ist kein zusätzlicher CLIP-Basisdownload erforderlich. Der bereits heruntergeladene FaRL-Checkpoint bleibt unverändert im Cache. Die Architekturkonfiguration und neue Adapterversion werden protokolliert; CLIP selbst behält seine bisherige Cacheidentität.

Bei diesem Fehler den laufenden FLIP-Versuch erst abschließen lassen. Danach die aktuelle Notebookdatei in einer frischen Python-Sitzung mit denselben Pfaden, Stichprobengröße, Seed und Richtlinien ausführen. Fertige Modellläufe werden wiederverwendet, der fehlgeschlagene FaRL-Lauf wird mit den vorhandenen Gewichten neu versucht. Lokale Regressionstests prüfen die feste Architektur und vollständige Gewichtsübernahme mit kleinen kontrollierten Tensoren; ein neuer echter FaRL-GPU-Lauf muss in Colab erfolgen. Der große Checkpoint und ausreichender RAM sind lokal nicht verfügbar.

Die bisherige breitere Q01–Q12-Matrix mit Teilmengen, Prompt-Ensembles und geometrischem Re-Ranking bleibt in `evaluation/scripts/retrieval_matrix.py` sowie `build_retrieval_matrix()` erhalten. Ihre Ergebnisse werden nicht mit P01–P10 vermischt. Die neuen Notebookdateien werden reproduzierbar aus `poster_notebook.py` erzeugt und enthalten Quellcode, keine privaten Bilder/Gewichte.

## Reproduzierbarkeit, Cache und Bewertungsgrundlage

- `gallery/manifest.json` und `gallery.csv`: akzeptierte IDs, relative Pfade, Dateihashes, Anzahl, Filterversion, Quellmanifest/SQLite-Zwischenstand und Fingerprint. Beim ersten Einfrieren müssen für **alle aktuell vorhandenen Bilddateien des gewählten Ordners** aktuelle Filterentscheidungen vorliegen. Review/rejected und Duplikate gelangen nicht in die Galerie. Eine absichtlich unvollständig hochgeladene FFHQ-Teilmenge kann das Programm nicht als solche erkennen; die Vollständigkeit bezieht sich auf den tatsächlich vorhandenen Ordnerinhalt.
- Vorhandene JSON-Manifeste oder lesende SQLite-Snapshots werden genutzt, ohne den laufenden Filterprozess zu verändern. Manuelle Overrides und deterministische Duplikatbereinigung werden für SQLite berücksichtigt. `IMAGE_FOLDER` darf einen alten Windows-/temporären Root ersetzen, wenn relative Pfade und Bildinhalt übereinstimmen.
- Neue SQLite-Vektor-Caches werden nur bei identischer Modell-/Preprocessing-Metadatenidentität und Bild-SHA verwendet. Auch alte Service-NPZ-Caches sind importierbar, wenn die gesamten IDs, der ursprüngliche Inhaltsfingerprint, Checkpoint und Preprocessing nachweislich übereinstimmen. Unverifizierbare Altbestände werden neu berechnet. Keine Gewichtskopien. Kein Modell mit unvollständiger Galerie geht in den Vergleich ein.
- Suchläufe werden nach jedem Prompt atomar gespeichert; fertige Läufe werden ohne erneutes Modellladen gelesen. Bildvektoren werden pro Batch in SQLite gesichert. Nach einem Verbindungsabbruch dieselben Pfade verwenden. Der zuletzt nicht abgeschlossene Batch/Prompt kann erneut laufen.
- Vorab festgelegte atomare Attribute und Gesamtbrauchbarkeitsdefinition stehen in `embedding_poster_prompts.json` und werden vor dem ersten Modelllauf in `protocol.json` eingefroren. Visuelle Passung zu „Mann/Frau“ ist keine Aussage zur Geschlechtsidentität.
- Für die Qualitätsrangfolge zählt exakt die gemeinsame vollständig bewertete Prompt-Schnittmenge aller ausdrücklich gewählten Modelle. Fehlende Urteile bleiben fehlend. `nicht beurteilbar` gilt als abgegebenes Attributurteil, wird aber aus dem Attributmittel ausgeschlossen; entsprechende Anzahlen werden ausgewiesen. Brauchbarkeit bleibt eine eigene manuelle Ja/Nein-Entscheidung.
- Hit@5 = Prompts mit mindestens einem brauchbaren Top-5-Treffer / gemeinsame bewertete Prompts. P@5 = brauchbare Treffer / (5 × gemeinsame bewertete Prompts). Attributwerte: erfüllt 1, teilweise 0,5, nicht erfüllt 0; nicht beurteilbar unbekannt. Rohscores sind **keine modellübergreifende Qualitätskennzahl**.
- Median der Online-Suchzeit umfasst Text-Encoding und Ranking bei bereits berechneten Bild-Embeddings, ohne Modellladen/Indexaufbau. FLIP + ITM enthält das erneute Bildlesen/Encoding und ITM-Re-Ranking. Zahl der zeitlich ausgewerteten Prompts und Einzelmessungen werden gespeichert; bei vorhandener gemeinsamer Bewertung wird auch dafür deren Schnittmenge verwendet. Ein einziger Durchlauf ersetzt keinen belastbaren Hardwarebenchmark.

## Ausgabedateien

Unter `OUTPUT_DIR/<de oder en>/`:

| Datei/Ordner | Inhalt |
|---|---|
| `protocol.json` | feste zehn Aufgaben, DE-Original, wirklicher Suchtext, Attribute, Seed |
| `cache-inventory.json`, `models/*/assets.json`, `last-run-status.json` | lokale Cachepfade, Größen, fehlende Assets und konkrete Blocker |
| `models/*/results.json`, `models/*/attempts/` | tatsächliche Checkpointmetadaten, vollständige Galerie, Top 5, Zeiten bzw. fehlgeschlagene Versuche |
| `top5.csv` | Prompt, Modell, Rang, Bild-ID/Pfad, Score, Checkpoint/Revision und Suchzeit |
| `blind/annotations.csv`, `blind/tasks.json`, `blind/images/`, `blind/*-kontakt-*.png/.pdf` | fortsetzbare Bewertung, dedupliziert je Prompt, ohne Modell/Rang |
| `private/blind-key.json` | separate Modell-/Rang-/Bild-ID-Zuordnung; vom Rater fernhalten |
| `grids/*-top5.png/.pdf` | vollständige unblinde Top-5-Raster je Modell/Prompt |
| `grids/poster-P03-P04.png/.pdf` | kompaktes Top-1-Paar mit Modellzeilen |
| `grids/poster-P05-P06.png/.pdf` | zweites frei konfigurierbares Top-1-Paar |
| `poster-table.csv` | kompakte deutsche Vier-Spalten-Tabelle: Modell, Hit@5, Precision@5, mediane Suchzeit |
| `metrics.json`, `model-summary.csv`, `attribute-summary.csv`, `auswertung.txt` | echte manuelle Qualitätswerte bzw. offene Felder, Laufzeiten, Attributpassung insbesondere P03/P04 und deutsche Einordnung |
| `poster-hit-at-5.png/.pdf`, `poster-hit-at-5-metrics.json` | erst nach echter gemeinsamer Bewertung; 350-dpi-PNG, PDF und zugehörige Bewertungsgrundlage |

Raster/Kontaktbögen: 300 dpi, Dunkelblau/Petrol/Lavendel. Ohne echte Modellläufe zeigen Poster-Raster ausdrücklich fehlende Ergebnisse; ohne echte Bewertungen werden keine Qualitätsbalken erzeugt. Wenn eine bestehende Bewertungsgrundlage wieder unvollständig wird, wandern ältere Hit-Grafiken nach `chart-history/`, damit sie nicht als aktuelles Ergebnis erscheinen.

## Lokal tatsächlich überprüft

Am 13.12.2026 aus `.cache/ffhq/manifest.json` den vorhandenen FFHQ-Ordner **05000** verwendet: **1.000 geprüft, 253 accepted, 741 review, 6 rejected**. Datenroot: benachbarter Ordner `../data`. Die historische Filterentscheidung wurde übernommen, nicht erneut mit veränderten Schwellenwerten erzeugt. Die Review-Bilder wurden nicht automatisch freigegeben.

Private lokale Ausgaben: `.cache/embedding-poster-review/gallery/` und `.cache/embedding-poster-review/de/`. Echte Bilder/Galeriezuordnung und technische Kontrollrechnung auf sechs Bildern bestanden. Kontrollfall: A trifft P01 mit zwei brauchbaren Bildern und P02 mit keinem → Hit@5 1/2, P@5 2/10. B trifft beide Prompts mit je einem brauchbaren Bild → Hit@5 2/2, P@5 2/10. Entfernt man ein P02-Urteil, zählt für beide Modelle nur P01. CSV-Zuordnung und Wiederholung ohne Verlust der Eingaben wurden geprüft. **Kontrollvektoren/-labels sind synthetisch und keine vortrainierte Modellinferenz oder Posterbewertung.**

Für **keines der sechs Retrieval-Adapter** waren die benötigten vollständigen Gewichte im geprüften lokalen Modell-/HF-/Torch-Cache vorhanden: alle Modellläufe mit ausgeschalteten Downloads wurden einzeln als blockiert protokolliert, keine realen Modelltreffer erzeugt. HF_HUB_CACHE: `C:\Users\amols\.cache\huggingface\hub` (existiert nicht); Torch-Hub-Standardpfad: `C:\Users\amols\.cache\torch\hub`. Keine HF-Repositories oder angefangenen HF-Downloads dort. Vorhandene FACER-Segmentierungsgewichte sind kein FaRL-Text-Bild-Checkpoint. Lokal installiertes Transformers 4.57.6 ist außerdem nicht die isolierte FLIP-4.40.2-Umgebung; `clip` fehlt. Lokaler Rechner: i3-1115G4, ca. 8 GB RAM, nur ca. 0,5 GB verfügbar bei Prüfung; keine CUDA-Inferenz begonnen. Keine großen Downloads.

Reproduktion des lokalen technischen Laufs (PowerShell, Repo-Root):

```powershell
.venv/Scripts/python.exe -m evaluation.scripts.poster_workflow --filter-manifest .cache/ffhq/manifest.json --data-root ../data --output .cache/embedding-poster-review --device cpu --models clip farl flip flip_itm hf-clip siglip2 --smoke
```

Das erstellt bei fehlenden Gewichten Galerie, Protokoll, technische Prüfberichte und Blocker; anschließend stoppt es vor dem Erzeugen eines leeren Bewertungspakets. Frühere Platzhalter-Raster bleiben als historische Artefakte erhalten und sind keine Modelltreffer. Der vorgesehene Modellvergleich muss danach in Colab mit verfügbaren Gewichten laufen. Nach echter Bewertung separat `--skip-models --evaluate` mit denselben Pfaden/Modellschlüsseln verwenden.

**Für die finale Poster-Grafik offen:** Colab-Lauf mit echten Retrieval-Gewichten, danach Blind-CSV manuell ausfüllen und den Auswertungsabschnitt ausführen. Keine Qualitätsrangfolge oder Empfehlung für ein bestes Modell ist aus dem bisherigen lokalen Smoke-Test ableitbar.

Automatisierte Prüfung: 44 gezielte Tests für den neuen Poster-Ablauf, Daten-/Embedding-Caches, bisherige Retrieval-/Bewertungsfunktionen und Notebook-Snapshots einschließlich Kompilierung bestanden. Testbilder/-encoder/-labels in den Unit-Tests sind kontrollierte Fixtures und keine echten Modellmessungen. Die eigentliche Paketinstallation und GPU-Inferenz in einer neuen Colab-Laufzeit bleiben auszuführen.
