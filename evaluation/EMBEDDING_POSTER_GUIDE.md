# FFHQ-Embeddingvergleich für das Poster

Stand: 14.12.2026. Einstieg für die ursprünglichen vier Varianten:
[retrieval_legacy_comparison_colab.ipynb](notebooks/retrieval_legacy_comparison_colab.ipynb).
Zusätzliches HF-CLIP/SigLIP2-Experiment:
[retrieval_comparison_colab.ipynb](notebooks/retrieval_comparison_colab.ipynb).

## Vorhandene Bewertungen einfach auswerten

Beide Notebooks starten jetzt mit `MODE='evaluate'`. `OUTPUT_DIR` zeigt auf den vorhandenen Stichprobenordner, z.B. `embedding-poster-sample-2000-seed-42`, ohne `/de` oder `/blind`. Auch ein direkter `de`-/`blind`-Pfad oder ein entpacktes Ergebnis-ZIP wird erkannt. Danach **Alle ausführen** wählen. Nach einem möglichen einmaligen Einrichtungsneustart nochmals **Alle ausführen**. Für diesen Modus genügen eine CPU-Laufzeit und die gespeicherten Dateien: `de/protocol.json`, `de/models/*/results.json`, `de/blind/tasks.json`, `de/private/blind-key.json` und die CSV. Originalbilder, Filtermanifest, Gewichte und Embedding-Caches werden nicht benötigt. Das vorhandene Protokoll wird direkt geladen; `RATING_GUIDELINES` wird dabei nicht neu eingefroren.

**Fehlender Galerie-Snapshot:** `gallery/manifest.json` wird nach Möglichkeit vollständig geprüft. Fehlt es, kann dieselbe Galerie aus einer vorhandenen `gallery.csv` oder aus `FULL_GALLERY_DIR` mit dem gespeicherten Seed rekonstruiert werden. Anzahl und kompletter ID-/Bildhash-Fingerprint müssen dabei exakt mit den Modellläufen übereinstimmen. Wiederhergestellte Metadaten liegen separat unter `evaluation-recovery/gallery/`; es werden keine Originalbilder gelesen oder Modelltreffer neu erzeugt. Wenn kein vollständiger Snapshot verfügbar ist, können Hit@5/P@5 dennoch aus den gespeicherten Top-5-Rängen und manuellen Labels berechnet werden. In diesem Fall werden konsistente Galeriezählung/Fingerprint, Suchtexte, Top-5-Ränge, Bildhashes und Blind-Zuordnungen geprüft; eine unabhängige Prüfung der vollständigen Galerie ist nicht möglich. Diese Einschränkung steht in `auswertung.txt`, `metrics.json` und `gallery-status.json`. Es wird kein vollständiges Galeriemanifest aus nur den Top-5-Bildern erfunden. Eine CSV allein ohne gespeicherte Modelltreffer reicht weiterhin nicht für die Auswertung.

`EVALUATION_MODELS='saved'` bedeutet ausdrücklich alle im Versuch gespeicherten Modellläufe, einschließlich unvollständiger Läufe. Die tatsächliche Liste steht in der Auswertung. Für einen festen Teilvergleich stattdessen eine Liste wie `['clip','farl','flip','flip_itm']` eintragen. Fehlende Modelle aus einer solchen Liste bleiben sichtbar und werden nicht automatisch entfernt.

Änderungen in Google Tabellen aktualisieren die ursprüngliche CSV nicht automatisch. Das vollständige Blatt als CSV oder TSV exportieren und unter `de/blind/annotations.csv` ersetzen. Komma, Semikolon und Tabulator werden automatisch erkannt; UTF-8 (mit/ohne BOM), UTF-16 mit BOM und Windows-1252 werden unterstützt. Es werden nur das Dateiformat und die äußere Schreibweise der Spaltennamen vereinheitlicht, keine Bewertungswerte ergänzt. Leere Endzellen bleiben leer. Das erkannte Format steht in `auswertung.txt` und `metrics.json`; die Originaldatei bleibt bei der Auswertung bytegleich erhalten. Alternativ `UPLOAD_ANNOTATIONS=True` setzen: die letzte Notebookzelle öffnet eine Dateiauswahl, prüft die Zuordnung und sichert vor dem Ersetzen die alte Datei unter `annotations-history/`. Ungültige oder abgeschnittene Dateien ersetzen keine vorhandenen Bewertungen. Ein fehlender echter Spaltenname wird zusammen mit der erkannten Kopfzeile gemeldet.

Die gemeinsame Auswertungs-/Exportzelle lädt jede CSV frisch, zeigt Quelle und Bewertungszahlen und erzeugt danach ein ZIP mit neuem UTC-Zeitstempel. Sie kann nach der Einrichtung auch einzeln erneut ausgeführt werden. Ein Prompt zählt, sobald für jedes ausgewählte Modell fünf Treffer vorliegen und mindestens eine Bewertung (auch unsicher) abgegeben wurde. Einzelne leere oder unsichere Bildurteile und Attribute schließen ihn nicht aus. Ganz unbewertete Prompts zählen nicht. `NB` zählt als beantwortetes Attribut, `usable` genügt einmal je Bild innerhalb desselben Prompts. `bewertungsstatus.csv` unterscheidet `eligible` (zählt mit) und `complete` (vollständig); `offene-bewertungen.csv` nennt weiterhin Bildnummern mit offenen Feldern. Die zugehörige CSV-Prüfsumme steht in `metrics.json`.

**Unsichere Entscheidungen zählen mit:** `unsicher`, `ja/unsicher`, `nein/unsicher`, `ja?`, `vielleicht`, `eher ja` oder `ja/nein` in `usable` bleiben offene Bildurteile; der bewertete Prompt bleibt im gemeinsamen Vergleich. **Hit@5 und Precision@5 zählen sichere Ja als bestätigte Untergrenze. Die zusätzlichen Spalten „möglich“ zählen alle offenen Bildurteile als möglicherweise brauchbar und bilden die Obergrenze.** Der Nenner bleibt n Prompts bzw. 5 × n Bilder. Beispiel: zwei Ja, ein Nein, zwei offene Urteile ergeben P@5 40–80 %, Hit@5 bleibt für diesen Prompt sicher 100 %. Ohne sicheres Ja, aber mit offenem Urteil liegt Hit@5 bei 0–100 %. Diese Bereiche sind Bewertungsgrenzen, keine statistischen Konfidenzintervalle. Leere Bildurteile innerhalb bewerteter Prompts werden ebenfalls im Bereich berücksichtigt und getrennt von ausdrücklich unsicheren Urteilen gezählt.

Steht in einer anderen Attributzeile desselben Bildes bereits `ja`, hält eine zusätzliche unsichere Angabe das Bild offen, unabhängig von der CSV-Reihenfolge. `unsichere-bewertungen.csv` nennt Originalwert, Feld, Prompt und Bildnummer; `prompt-summary.csv` zeigt die bestätigten und möglichen Werte je Modell und Prompt. Ein unsicheres `rating` schließt den Prompt ebenfalls nicht aus, geht aber nicht in das Attributmittel ein; es wird nicht automatisch in `NB` oder teilweise erfüllt umgedeutet. Ein ausdrücklich eingetragenes `NB` bleibt ein beantwortetes, nicht beurteilbares Attribut; `1` bleibt teilweise erfüllt. Hinweise ausschließlich in `reason` ändern keine Entscheidung und gelten allein nicht als Bewertung. Die Original-CSV wird nicht umgeschrieben. Tatsächlich widersprüchliche eindeutige Ja/Nein-Angaben bleiben ein Zuordnungsfehler und müssen korrigiert werden.

**Mehrere brauchbare Alternativen:** Neben Hit@5 (= mindestens ein brauchbares Bild) werden die Erfolgsquoten für **mindestens zwei** und **mindestens drei brauchbare Bilder unter Top 5** gespeichert. Formel: Anzahl der Prompts mit mindestens m sicheren Ja / gemeinsame bewertete Prompts, m = 1, 2, 3. Mögliche Obergrenzen berücksichtigen zusätzlich offene Bildurteile. Diese Maße heißen ausdrücklich „Erfolg ≥2/≥3 von 5“; sie sind keine Suche nur unter den ersten zwei/drei Rängen. Für die Auswahl eines Startbildes beschreibt ≥2 mehrere brauchbare Optionen, ≥3 eine breitere Auswahl. Precision@5 beschreibt zusätzlich den durchschnittlichen Anteil brauchbarer Bilder, aber nicht deren Verteilung auf einzelne Prompts. Alle Maße verwenden denselben Prompt-Satz. Die Zusatzquoten wurden nachträglich explorativ ergänzt; ursprüngliches Hit@5 und Precision@5 bleiben erhalten. Export: `success-thresholds.csv` mit Anzahlen/Nennern und Quoten sowie `success-thresholds.pdf/.png` als Grafik mit drei Schwellen.

Für neue Suchläufe `MODE='generate'` setzen und eine passende GPU-Laufzeit wählen; der bisherige Galerie-/Modellablauf bleibt verfügbar. Nach der manuellen Bewertung wieder auf `evaluate` wechseln.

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

Bereits ausgefüllte CSV als UTF-8 unter dem im Notebook ausgegebenen Pfad `EXPERIMENT/blind/annotations.csv` speichern (vorher eigene Kopie sichern). Das aktualisierte Notebook mit `MODE='evaluate'` ausführen; keine neuen Modellläufe nötig. Bei allen ausgewählten Modellen mindestens teilweise bewertete Prompts zählen mit, auch bei Unsicherheit. Die Ausgabe `Gemeinsam ausgewertete Prompts` nennt die verwendete Teilmenge; offene Bildurteile werden durch bestätigte und mögliche Werte sichtbar. Anschließend die Ergebnis-ZIP neu exportieren. Eine bereits geöffnete alte Colab-Datei aktualisiert sich nicht automatisch.

## Anleitung in Colab

1. Das Legacy-Notebook in einer **frischen Python-3.12-GPU-Laufzeit** öffnen. Oben `PROJECT_FOLDER`, `IMAGE_FOLDER`, `FILTER_MANIFEST`, `OUTPUT_DIR` und `MODEL_CACHE_ROOT` anpassen. `IMAGE_FOLDER` ist der vorhandene FFHQ-Root über `05000/`, `06000/` usw., auch eine Drive-Verknüpfung zum freigegebenen Bestand. Originalbilder werden gelesen, nicht kopiert. Ergebnisse und Modellcache auf dem eigenen Drive ablegen; ausreichend Speicher einplanen.
2. Einstellungen, Einrichtung und **Treffer erzeugen** ausführen. Nach dem einmaligen automatischen Installationsneustart „Alle ausführen“. Standard ist jetzt `BATCH='all'` für den Vollbestand mit den erwarteten Anzahlen oben. Optional wählt `BATCH='auto'` den lexikografisch ersten derzeit vollständig gefilterten Unterordner mit mindestens fünf akzeptierten Bildern; dafür beide erwarteten Anzahlen bewusst auf `None` setzen. Bereits gespeicherte Galerie bleibt unverändert. Für einen neuen Vergleich neuen `OUTPUT_DIR` wählen.
3. Die Cacheübersicht prüfen. `ALLOW_MODEL_DOWNLOAD=False` verwendet vorhandene Gewichte und protokolliert fehlende Assets pro Modell. **Nur für den bewusst gewünschten ersten Download in Colab** auf `True` ändern und die Modellzelle wiederholen. Die Modelle werden nacheinander geladen; FLIP und FLIP + ITM teilen ihre Bildvektoren. Ein fehlgeschlagenes Modell hält die unabhängigen Modelle nicht auf. Batchgröße 4 ist kein Bestandslimit.
4. **Treffer bewerten:** ausschließlich `blind/` ansehen. Kontaktbögen/Einzelbilder und `annotations.csv` herunterladen oder auf Drive bearbeiten. Jede Attributzeile mit `erfüllt`, `teilweise erfüllt`, `nicht erfüllt` oder `nicht beurteilbar` ausfüllen. `usable` mindestens einmal pro Bild mit `ja`/`nein`, optionale Begründung in `reason`. Die Datei mit UTF-8 und unveränderten IDs/Spalten am selben Pfad speichern. Bestehende Eingaben bleiben bei erneutem Lauf erhalten; neue Modelle ergänzen Aufgaben und bewahren bestehende Kontaktbogenpositionen. Die Reihenfolge ist beim ursprünglichen Export mit Seed 42 gemischt.
5. **Ergebnisse auswerten** ausführen. `EVALUATION_MODELS` bestimmt ausdrücklich, welche Modelle verglichen werden. Ein fehlendes Modell wird nicht automatisch ausgeschlossen. Hit@5/P@5 verwenden dieselben gemeinsamen mindestens teilweise bewerteten Prompts mit je fünf Treffern. Unsicherheit und einzelne leere Urteile bleiben enthalten; bestätigte Untergrenzen und mögliche Obergrenzen werden ausgewiesen. Bei bewusstem Teilvergleich diese Liste ändern und die Auswertungszellen wiederholen. Ohne gemeinsame echte Bewertungen gibt es keine Hit@5-Grafik.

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
- Es zählt die gemeinsame mindestens teilweise bewertete Prompt-Schnittmenge aller ausdrücklich gewählten Modelle. Pro Modell müssen fünf gespeicherte Treffer und mindestens eine echte Bewertung vorliegen. Vollständigkeit wird separat ausgewiesen. `nicht beurteilbar` gilt als abgegebenes Attributurteil, wird aber aus dem Attributmittel ausgeschlossen; fehlende und unsichere Attribute werden separat gezählt. Brauchbarkeit bleibt ein eigenes manuelles Urteil.
- Hit@5 (bestätigt) = Prompts mit mindestens einem sicheren Ja / gemeinsame bewertete Prompts. P@5 (bestätigt) = sichere Ja / (5 × gemeinsame bewertete Prompts). Die möglichen Obergrenzen zählen zusätzlich offene Bildurteile als möglicherweise brauchbar. Damit bleiben Unsicherheit und leere Urteile sichtbar, ohne Nenner zu verkleinern oder halbe Treffer zu erfinden. Attributwerte: erfüllt 1, teilweise 0,5, nicht erfüllt 0; nicht beurteilbar unbekannt. Rohscores sind **keine modellübergreifende Qualitätskennzahl**.
- Erfolg ≥2/≥3 von 5 = Prompts mit mindestens zwei/drei sicheren brauchbaren Top-5-Bildern / gemeinsame bewertete Prompts. Die mögliche Obergrenze zählt offene Bildurteile zusätzlich als möglicherweise brauchbar. Anzahl und Nenner werden neben den Quoten gespeichert; ≥1 stimmt exakt mit Hit@5 überein. Alle drei Schwellen bleiben gemeinsam sichtbar.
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
| `poster-table.csv` | bestätigtes Hit@5/P@5, Erfolg ≥2/≥3 von 5, mögliche Obergrenzen, mediane Suchzeit, ausgewertete Prompts, unsichere/leere Bildurteile und Status |
| `prompt-summary.csv` | sichere Ja/Nein, unsichere/leere Bildurteile und bestätigte/mögliche Hit@5/P@5-Werte je Modell und Prompt |
| `success-thresholds.csv`, `success-thresholds.pdf/.png` | Anzahlen/Nenner und Erfolgsquoten für mindestens ein/zwei/drei brauchbare Top-5-Bilder, bestätigt und möglich; Vergleichsgrafik mit drei Schwellen |
| `bewertungsstatus.csv`, `offene-bewertungen.csv` | Fortschritt pro Modell/Prompt sowie Bildnummern und konkret fehlende Bewertungen |
| `unsichere-bewertungen.csv` | unsichere Originalangaben mit Prompt, Bildnummer und Feld; keine automatische Ja/Nein- oder NB-Zuordnung |
| `gallery-status.json`, optional `evaluation-recovery/gallery/` | Nachweis der verwendeten Galerie-Metadaten, geprüfte Wiederherstellung oder ausdrücklich fehlender vollständiger Snapshot |
| `annotations-history/` | unveränderte Sicherungen der vorherigen CSV bei einem bestätigten Upload |
| `metrics.json`, `model-summary.csv`, `attribute-summary.csv`, `auswertung.txt` | echte manuelle Qualitätswerte bzw. offene Felder, Laufzeiten, Attributpassung insbesondere P03/P04 und deutsche Einordnung |
| `poster-hit-at-5.png/.pdf`, `poster-hit-at-5-metrics.json` | erst nach echter gemeinsamer Bewertung; 350-dpi-PNG, PDF und zugehörige Bewertungsgrundlage |

Raster/Kontaktbögen: 300 dpi, Dunkelblau/Petrol/Lavendel. Ohne echte Modellläufe zeigen Poster-Raster ausdrücklich fehlende Ergebnisse; ohne echte Bewertungen werden keine Qualitätsbalken erzeugt. Wenn eine bestehende Bewertungsgrundlage wieder unvollständig wird, wandern ältere Hit-Grafiken nach `chart-history/`, damit sie nicht als aktuelles Ergebnis erscheinen.

## Festgehaltener Colab-Ergebnisstand vom 14.12.2026

Quelle: `embedding-poster-results-20261214T142003257587Z.zip`. Alle sechs gespeicherten Modellläufe verwenden dieselbe Galerie: **2.000 Bilder**, feste Stichprobe mit **Seed 42** aus **13.163 akzeptierten Bildern**. Die Neuauswertung verwendet unveränderte Rankings, Suchzeiten und manuelle Urteile; keine erneute Modellinferenz. SHA-256 der verwendeten `blind/annotations.csv`: `46942c347b94f5e9965176f45b962e4f6e04f8c8b23c26e119573cc8bd62ad26`.

Gemeinsame deutsche Prompts: **P01, P02, P03, P04, P07, P08**. P05, P06, P09 und P10 sind unbewertet. Je Modell fließen sechs Prompts mit insgesamt 30 Top-5-Treffern ein. Acht Bild/Prompt-Paare sind ausdrücklich unsicher; Unsicherheit schließt den Prompt nicht aus. Bereiche zeigen sicher bestätigte bis zusätzlich mögliche Werte, keine Konfidenzintervalle.

| Modell | ≥1 brauchbar | ≥2 brauchbar | ≥3 brauchbar | Precision@5 bestätigt–möglich |
|---|---:|---:|---:|---:|
| CLIP | 6/6 | 6/6 | 6/6 | 86,7–90 % |
| FaRL | 6/6 | 6/6 | 2/6 | 60 % |
| FLIP | 5/6 | 4–5/6 | 2–3/6 | 40–60 % |
| FLIP + ITM | 6/6 | 5/6 | 4/6 | 66,7–70 % |
| HF-CLIP | 6/6 | 6/6 | 6/6 | 86,7–90 % |
| SigLIP2 | 5/6 | 5/6 | 4/6 | 63,3 % |

Vorläufige Empfehlung für den Prototyp: **HF-CLIP**. Es liefert bei jedem der sechs bewerteten Prompts mindestens vier sicher brauchbare Bilder, insgesamt 26/30; SigLIP2 liefert 19/30. Original-CLIP erreicht dieselbe Qualität. HF-CLIP ist bereits im gleichen HF-Encoder-Ablauf des Prototyps verfügbar und benötigt einen passenden eigenen Embedding-Index. Die gemessene mediane Online-Suchzeit beträgt für HF-CLIP rund 10,9 ms; Modellladen und Indexaufbau sind dabei ausgeschlossen.

Die Aussage gilt für diese sechs explorativ bewerteten Prompts und diese Galerie. Ein einzelner Prompt entspricht bei sechs Prompts 16,7 Prozentpunkten. Die Quoten ≥2/≥3 sind eine nach Sichtung der ursprünglichen Ergebnisse ergänzte Beschreibung, kein zusätzlicher unabhängiger Test. Für einen abschließenden Vergleich die übrigen Prompts bewerten und dieselben Definitionen sowie die gemeinsame Modell-/Prompt-Basis beibehalten. CSV/JSON, Grafik und `auswertung.txt` gemeinsam mit der Original-CSV, den Modellläufen und dem Galerie-/Protokollnachweis im Ergebnis-ZIP aufbewahren.

## Lokal tatsächlich überprüft

Am 13.12.2026 aus `.cache/ffhq/manifest.json` den vorhandenen FFHQ-Ordner **05000** verwendet: **1.000 geprüft, 253 accepted, 741 review, 6 rejected**. Datenroot: benachbarter Ordner `../data`. Die historische Filterentscheidung wurde übernommen, nicht erneut mit veränderten Schwellenwerten erzeugt. Die Review-Bilder wurden nicht automatisch freigegeben.

Private lokale Ausgaben: `.cache/embedding-poster-review/gallery/` und `.cache/embedding-poster-review/de/`. Echte Bilder/Galeriezuordnung und technische Kontrollrechnung auf sechs Bildern bestanden. Kontrollfall: A trifft P01 mit zwei brauchbaren Bildern und P02 mit keinem → Hit@5 1/2, P@5 2/10. B trifft beide Prompts mit je einem brauchbaren Bild → Hit@5 2/2, P@5 2/10. Nach der aktuellen Regel bleibt P02 auch bei einem einzelnen offenen Urteil enthalten; Unter- und Obergrenze weisen dessen möglichen Einfluss aus. CSV-Zuordnung und Wiederholung ohne Verlust der Eingaben werden geprüft. **Kontrollvektoren/-labels sind synthetisch und keine vortrainierte Modellinferenz oder Posterbewertung.**

Für **keines der sechs Retrieval-Adapter** waren die benötigten vollständigen Gewichte im geprüften lokalen Modell-/HF-/Torch-Cache vorhanden: alle Modellläufe mit ausgeschalteten Downloads wurden einzeln als blockiert protokolliert, keine realen Modelltreffer erzeugt. HF_HUB_CACHE: `C:\Users\amols\.cache\huggingface\hub` (existiert nicht); Torch-Hub-Standardpfad: `C:\Users\amols\.cache\torch\hub`. Keine HF-Repositories oder angefangenen HF-Downloads dort. Vorhandene FACER-Segmentierungsgewichte sind kein FaRL-Text-Bild-Checkpoint. Lokal installiertes Transformers 4.57.6 ist außerdem nicht die isolierte FLIP-4.40.2-Umgebung; `clip` fehlt. Lokaler Rechner: i3-1115G4, ca. 8 GB RAM, nur ca. 0,5 GB verfügbar bei Prüfung; keine CUDA-Inferenz begonnen. Keine großen Downloads.

Reproduktion des lokalen technischen Laufs (PowerShell, Repo-Root):

```powershell
.venv/Scripts/python.exe -m evaluation.scripts.poster_workflow --filter-manifest .cache/ffhq/manifest.json --data-root ../data --output .cache/embedding-poster-review --device cpu --models clip farl flip flip_itm hf-clip siglip2 --smoke
```

Das erstellt bei fehlenden Gewichten Galerie, Protokoll, technische Prüfberichte und Blocker; anschließend stoppt es vor dem Erzeugen eines leeren Bewertungspakets. Frühere Platzhalter-Raster bleiben als historische Artefakte erhalten und sind keine Modelltreffer. Der vorgesehene Modellvergleich muss danach in Colab mit verfügbaren Gewichten laufen. Nach echter Bewertung separat `--skip-models --evaluate` mit denselben Pfaden/Modellschlüsseln verwenden.

**Für die finale Poster-Grafik offen:** Colab-Lauf mit echten Retrieval-Gewichten, danach Blind-CSV manuell ausfüllen und den Auswertungsabschnitt ausführen. Keine Qualitätsrangfolge oder Empfehlung für ein bestes Modell ist aus dem bisherigen lokalen Smoke-Test ableitbar.

Automatisierte Prüfung: 44 gezielte Tests für den neuen Poster-Ablauf, Daten-/Embedding-Caches, bisherige Retrieval-/Bewertungsfunktionen und Notebook-Snapshots einschließlich Kompilierung bestanden. Testbilder/-encoder/-labels in den Unit-Tests sind kontrollierte Fixtures und keine echten Modellmessungen. Die eigentliche Paketinstallation und GPU-Inferenz in einer neuen Colab-Laufzeit bleiben auszuführen.
