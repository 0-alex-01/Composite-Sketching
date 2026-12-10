# Facial Retrieval Lab

Unabhängiger Branch `experiment/face-retrieval`, Basis `f5d2da0`.
Der Manipulationsprototyp und sein Qwen-Vertrag werden nicht geändert oder
importiert. Es geht ausschließlich um attributbasierte Auswahl eines Startbildes.

## Start: lokale Oberfläche, Modelle in Colab

1. **`start_retrieval.cmd` doppelklicken** oder im Repository:

   ```powershell
   .venv/Scripts/python.exe -m src.face_retrieval
   ```

2. Der Browser öffnet **http://localhost:8770**. Der voreingestellte Bildordner ist
   `C:\Users\amols\Documents\Unikram\5.Semester\Advances_Int_Systems\data`.
   Unter **Ordner ändern** oder mit `--dataset PFAD` lässt er sich ersetzen.
3. **Bildordner laden** prüft alle unterstützten Bilddateien rekursiv.
   Aktuell wurden die 1000 PNGs unter `05000/` erfolgreich gelesen, keine defekt.
4. `notebooks/face_retrieval_experiments.ipynb` in einer **frischen Colab-GPU-Laufzeit
   mit Python 3.12** starten, beispielsweise Laufzeitversion 2026.07.
5. Alle Notebookzellen ausführen. **Einrichtung & Colab** in der lokalen Oberfläche
   öffnen und Dienst-Adresse sowie Verbindungscode übernehmen.
6. Modelle wählen und **Bilder übertragen & indexieren** anklicken. Die Originale
   werden unverändert in begrenzten, fortsetzbaren Paketen nach Colab übertragen.
   Der erste Durchlauf lädt Modellgewichte und erzeugt Embeddings. Das kann dauern.
7. Q01–Q10 einzeln oder **Alle 10 Testbeschreibungen** ausführen. Standardanzeige:
   fünf Bilder je Modell, umschaltbar auf zehn. Auch eigene Beschreibungen sind möglich.
8. **Blind bewerten** blendet die Ergebniszeilen aus. Pro eindeutiger
   Bild-Abfrage-Kombination alle angefragten Attribute bewerten. **Unsicher** ist
   eine eigene gültige Antwort. Eigene Abfragen benötigen dafür selbst definierte
   Attribute, je ein Attribut pro Zeile.
9. **Ergebnisse exportieren** erzeugt CSV/JSON, Labels, Kennzahlen, Laufzeiten,
   Konfigurationen und Vergleichsabbildungen. **Als Startbild wählen** exportiert
   eine unveränderte Bildkopie und deren Quellpfad, ohne Integration in die Manipulation.

Das lokale Startfenster offen lassen. Mit Strg+C beenden. Alternativer Port:
`--port 8771`. Lokale Ergebnisse liegen unter `.cache/face_retrieval/results`;
abweichender Ergebnisordner über `--results PFAD`. Die aktive Bewertung und
Abfrageergebnisse werden dort pro Datenfingerabdruck gespeichert und beim
erneuten Laden desselben Bestands wiederhergestellt.

Die lokale Laufzeit verwendet lediglich vorhandenes NumPy/Pillow/Matplotlib und
die Python-Standardbibliothek. Die Colab-Abhängigkeiten sind separat in
`requirements-colab.txt` festgelegt. Kein `uv sync` für das bestehende Projekt
nötig und keine Änderung seiner Paketvorgaben. Colabs zusammengehörige
CUDA-PyTorch-/torchvision-Installation bleibt erhalten. Es gibt keinen
vollständigen Linux-/Colab-Lockfile. Erstinstallation benötigt Internetzugriff.

## Verifizierte Quellen und Modellstatus

| Variante | Offizielle Quelle / Checkpoint | Inferenz |
|---|---|---|
| CLIP ViT-B/32 | [OpenAI CLIP](https://github.com/openai/CLIP/tree/a1d071733d7111c9c014f024669f959182114e33), Code-Commit fixiert | Offizielles `clip.load`, Preprocessing und Bild-/Textencoder, normalisierte 512-D-Repräsentationen, Kosinus |
| FaRL FaceCLIP | [FaRL-Anleitung](https://github.com/FacePerceiver/FaRL#use-farl-as-faceclip), offizielles `FaRL-Base-Patch16-LAIONFace20M-ep16.pth` | CLIP-ViT-B/16-Struktur einschließlich Textencoder; vollständiges Laden aller Inferenzgewichte erforderlich, normalisierte 512-D-Repräsentationen |
| FLIP Embeddings | [OpenFace-CQUPT/FLIP](https://huggingface.co/OpenFace-CQUPT/FLIP), Revision `a699427d1ea8bcfdd6c6a10cee90b711cb1f41ad`, `ckpt/FLIP-base.pth` | Offizielle Vision-/BERT-Klassen und 256-D-Projektionen; Kosinus |
| FLIP Cross-Attention | dieselben Gewichte; `FLIP-demo/eval/pretrain_eval.py` derselben Revision | Kosinus-Vorauswahl von maximal 256 Kandidaten, dann Kosinus + positiver ITM-Logit; separat auswerten |

FLIP bezeichnet ausdrücklich die FaceCaption-15M-Variante aus dem
[Autorenrepository](https://github.com/ddw2AIGROUP2CQUPT/FLIP), nicht Meta FLIP,
Anti-Spoofing-FLIP oder FLIP-80M. Das veröffentlichte Demo-`main.py` importiert
eine nicht vorhandene `FLIP`-Klasse. Der Adapter verwendet deshalb die
veröffentlichten Komponenten aus `models/fflip.py` und `models/mm.py` und baut
die für Inferenz benötigten Encoder und Köpfe zusammen. Der einzige Eingriff
in den heruntergeladenen Quelltext ist die Umbenennung des generischen
Import-Namens `models.mm` in einen eigenen Namensraum. Es wird nicht trainiert.

Alle benötigten Inferenzgewichte müssen im Checkpoint mit passender Form
vorliegen. Zusätzliche Pretraining-/Momentum-/Queue-Gewichte werden ignoriert;
fehlende oder unpassende Inferenzgewichte führen zum Fehler, niemals zur
Auswertung zufälliger Gewichte. Lädt ein Modell nicht, wird es mit Fehlerhinweis
übersprungen. Es wird nicht durch Bild-zu-Bild-Suche ersetzt.

FLIP verwendet das offizielle Resize auf 224×224 und die veröffentlichten
Normalisierungswerte. Text wird nach offizieller Evaluation mit maximal 65
Tokens verarbeitet und dabei gegebenenfalls gekürzt. BERT-Tokenizer-Revision
ist fixiert; `[DEC]`/`[ENC]` werden wie im Quellcode hinzugefügt. Bei der
ITM-Evaluation werden wie im veröffentlichten Evaluator die ursprünglichen
Input-IDs verwendet. CLIP/FaRL verwenden den offiziellen CLIP-Transform und
Tokenizer mit 77 Tokens; zu lange Beschreibungen werden abgewiesen.

Die Architekturen und öffentlichen Checkpointpfade sind geprüft.
**Keines der drei pretrained Modelle wurde in dieser Sitzung mit seinen echten
Gewichten ausgeführt.** Die öffentliche FLIP-Komponentenimplementierung wurde
zusätzlich in einer isolierten lokalen Umgebung mit Transformers 4.40.2,
Timm 0.9.16 und PyTorch 2.14.1+cpu importiert und mit verkleinerten, zufällig
initialisierten Konfigurationen durch Bild-, Text- und Cross-Attention-Vorwärtsläufe
geprüft. Das ist ausschließlich ein API-Kompatibilitätsnachweis, kein Retrieval-
oder Checkpointqualitätsnachweis. Ein vollständiger Colab-Lauf steht aus.

## Daten, Cache und Laufzeiten

- Alle Modelle erhalten denselben validierten Manifestbestand. IDs sind
  SHA-256-Ableitungen relativer Dateipfade und bleiben bei unverändertem
  Dateinamen stabil. Der Datenfingerabdruck enthält zusätzlich Inhaltsprüfsummen,
  Bildgrößen und Dateigrößen. Defekte Bilder werden protokolliert und für alle
  Modelle gemeinsam ausgeschlossen. Abweichungen von 1000 gültigen Bildern
  werden angezeigt; keine stille Nachfüllung oder Stichprobenziehung.
- Originale werden ausschließlich gelesen. Die GPU-Kopie wird beim Upload
  gegen Inhaltshash, Größe und Manifest geprüft. Es findet keine vorgelagerte
  gemeinsame Bildskalierung statt: jedes Modell verwendet sein eigenes
  offizielles Preprocessing auf denselben Bildern.
- Colab-Caches: `WORKSPACE/indexes/<Konfigurationshash>/embeddings.npz` und
  `manifest.json`. Enthalten IDs, normierte Features, Datasetfingerabdruck,
  Checkpoint-/Quellcodehashes, Preprocessing, Dimension, Software-/Hardwareangaben,
  Extraktionszeit, Batchgröße und Speicherbedarf. Die Arrays werden ebenfalls
  per Prüfsumme geprüft. Inkompatible/beschädigte Caches werden neu erzeugt.
- Pro Abfrage werden Bildembeddings wiederverwendet. Cross-Attention berechnet
  Bildtokens nur für die gewählten Kandidaten erneut, um große persistente
  Token-Caches zu vermeiden. Diese zusätzliche Encoderarbeit ist in der
  Reranking-Latenz enthalten; ein Performancevergleich muss das berücksichtigen.
- Modellladen, Bildextraktion, Textencoding, Kosinussuche und Reranking sind
  getrennte Größen. Retrieval-Latenz bedeutet Suche einschließlich Reranking,
  ohne Download, Netzübertragung, Indexieren oder Modellladen. Die Messdaten
  dokumentieren diese Definition ausdrücklich. Ergebnisse und Messungen
  tragen dieselbe GPU-Auftrags-ID.
- Es bleibt nur ein Modell auf der GPU. Beim Wechsel werden Referenzen und
  GPU-Cache freigegeben. FLIP und FLIP-ITM teilen denselben Encoder.
- Ein Colab-Neustart verliert `/content`. Für wiederholte Sitzungen kann
  `WORKSPACE` nach eigenständigem Mounten auf einen Drive-Ordner zeigen.
  Keine automatische Drive-Einbindung. Verbindungscodes liegen nur im Speicher,
  nicht in Exporten oder Browser-Storage. Der Dienst ist authentifiziert und
  erwartet HTTPS beziehungsweise lokalen HTTP-Zugriff.

## Bewertung

Attribut-Match-Rate = Anzahl `present` / (`present` + `absent`). `uncertain` und
fehlende Labels gehen nicht in diesen Nenner ein und werden getrennt gezählt.
Die Annotation-Coverage enthält auch explizit unsichere Labels und wird je
Abfrage ausgegeben. Ohne bekannte Labels ist die Rate `null`, nicht 0.

AMR@5 und AMR@10 beschränken die gerankten Bilder auf Rang ≤5 beziehungsweise
≤10. Pro-Abfrage-Raten poolen die angefragten Attributentscheidungen innerhalb
dieser Abfrage. Kategorien mitteln die gelabelten Abfragen derselben Kategorie;
der Gesamt-Makrowert ist der ungewichtete Mittelwert der gelabelten
Abfrageraten. Anzahl gelabelter, durchgeführter und erwarteter Abfragen wird
mitberichtet. Teilbewertungen sind keine vollständige Benchmark.

Identische Bild-Abfrage-Paare werden über alle Modellvarianten dedupliziert.
Der optionale Blindmodus mischt sie reproduzierbar mit Seed 42 und blendet
Ergebniszeilen aus. Im Bewertungsbereich stehen nie Modellname, Rang oder Score.
`relevance_metrics()` unterstützt später unabhängig erhobene Relevanzlabels
für Precision@k und nDCG@k; bei unvollständigen Labels für die Trefferliste
werden keine Werte erfunden. Der nDCG-Idealrang basiert auf den gelieferten
Relevanzurteilen, weshalb eine vollständige Sammlungsevaluation entsprechend
vollständige Labels benötigt.

Scores verschiedener Modellvarianten sind nicht direkt vergleichbar.
FaRL/FLIP verwenden ViT-B/16, die verlangte CLIP-Baseline ViT-B/32: Ein
Unterschied ist deshalb nicht allein dem Gesichts-Pretraining zuzuordnen.
Die im Autorenpaper berichteten FLIP-Downstreamwerte schließen teilweise
angepasste lineare Köpfe ein; sie werden nicht als unsere Zero-Shot-Ergebnisse
übernommen. Ohne ausgeführte Modelle und menschliche Labels gibt es keine
neuen Leistungsbehauptungen.

## Exporte und Prüfungen

Export-ZIP enthält Ergebnisse als CSV/JSON, Attributlabels als CSV/JSON,
aggregierte Kennzahlen, Zeit-/Speichermessungen, vollständige Daten-/Modell- und
Abfragekonfiguration sowie 250-dpi-PNG-Vergleiche mit einer Zeile pro Variante,
fünf Bildern je Zeile, Rang/Score/ID und Originalabfrage. Top-k ist in der
Visualisierungsfunktion konfigurierbar. Ergebnisse liegen in einem eigenen
Experimentverzeichnis. Bilder und Gewichte werden nicht committed.

```powershell
.venv/Scripts/python.exe -m unittest tests.test_face_retrieval tests.test_face_retrieval_http tests.test_face_retrieval_notebook -v
```

Ausgeführt: **13 Tests erfolgreich**. Reales Lesen/Prüfen des bereitgestellten
Bestands: **1000 gültige Bilder, 0 defekte**, Fingerabdruck
`4e078b446680d744346113fd4bf314062edf2e6403969fb4106457c0857a2cb9`.
Die Browseroberfläche wurde mit lokalem Edge geladen und visuell geprüft.
Vertragstests prüfen Cachewiederverwendung/-beschädigung, normierte Suche,
getrennte Reranking-Scores, Modellwechsel/Teilfehler, fehlende Gewichte,
manuelle Nenner und deduplizierte Blindaufgaben, echte Abbildungs-/Dateiexporte,
authentifizierten HTTP-Transport, fortgesetzte Uploads, Auswahl/Labels/Persistenz,
Snapshotintegrität und Notebooksyntax. GPU-Encoder sind dabei ausdrücklich
kontrollierte Ersatzimplementierungen. Es wurden weder echte Modellresultate
noch erfundene menschliche Annotationen als wissenschaftliches Ergebnis gespeichert.

Notebook neu erzeugen:

```powershell
.venv/Scripts/python.exe -m src.face_retrieval.prepare_colab
```

Offen: tatsächliche Colab-Installation, Laden der drei Originalcheckpoints,
GPU-Durchlauf aller Abfragen, reale Relevanz-/Attributbewertung und ein
belastbarer Modellvergleich. Kein Eingriff in Gesichtsbearbeitung, Qwen-Vertrag
oder bestehende experimentelle Notebooks.
