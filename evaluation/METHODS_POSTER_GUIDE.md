# Bildvergleich mit einem Modell pro Notebook

Die neue Auswertung vergleicht dieselben drei Bilder anhand von drei festen Wünschen. Jeder Wunsch beginnt wieder mit dem Original. Qwen wird hier nicht geladen: Die Werkzeugaufträge und die Textprompts sind bereits festgelegt. Gemessen wird die Bildbearbeitung der verschiedenen Ansätze.

| Prompt | Gemeinsamer Wunsch |
| --- | --- |
| M01 | Die gesamte Nase mittel breiter machen. |
| M02 | Beide Lippen mittel voller machen. |
| M03 | Einen natürlichen Vollbart hinzufügen. |

Die deutschen Wünsche und englischen Modellprompts stehen in [methods_three_prompts.json](configs/methods_three_prompts.json). Sie werden mit den Eingaben eingefroren. Änderungen an Prompts oder Bildern benötigen einen neuen `EXPERIMENT_NAME`.

**Korrigierte Fassung vom 18.12.2026:** `EXPERIMENT_NAME='methods-three-prompts-v2'` verwenden und alle Modellnotebooks aus derselben neuen Fassung nehmen. Version 1 hatte SDXL auf 512 Pixel begrenzt und den Bart als `custom` übergeben; damit fehlte der Gesichtsausschnitt aus dem Prototyp. Die bisherigen ZIPs bleiben als erster Versuch erhalten. Version 2 ist eine neue Versuchsbedingung, deren Bildqualität erst im neuen GPU-Lauf beurteilt werden kann. [Prüfung der ersten Ergebnisse](reports/METHODS_RUN_AUDIT_2026-12-18.md).

Die anschließend gespeicherten vollständigen Version-2-Läufe sind im
[Bildmodellvergleich](reports/methods-comparison-20261218/REPORT.md) ausgewertet.
Der Bericht nennt die tatsächlich verwendete Quellversion und trennt Messwerte,
Sichtprüfung und weiterhin offene Modellversuche.

## Einzelne Modellläufe

| Notebook | Geladener Ansatz | Ergebniszellen bei drei Bildern |
| --- | --- | --- |
| [Warping](notebooks/methods_warp_colab.ipynb) | lokale geometrische Bearbeitung, ohne generatives Bildmodell | 6 Bilder, 3 N/A für Bart |
| [MaskGAN](notebooks/methods_maskgan_colab.ipynb) | ein Generator, globale und lokal zusammengesetzte Variante | 12 Bilder, 6 N/A für Bart |
| [SDXL](notebooks/methods_sdxl_colab.ipynb) | SDXL Inpainting | 9 Bilder |
| [FLUX Fill](notebooks/methods_flux_fill_colab.ipynb) | FLUX.1-Fill-dev | 9 Bilder |
| [FLUX Kontext](notebooks/methods_flux_kontext_colab.ipynb) | FLUX.1-Kontext-dev | 9 Bilder |

Jedes Notebook in einer eigenen Python-3.12-Laufzeit ausführen. Beim Wiederverwenden einer Laufzeit vorher die Python-Sitzung neu starten. Die vorherigen Gewichte bleiben dann im lokalen Dateicache, werden aber nicht als weiteres Bildmodell auf der GPU gehalten.

1. `PROJECT_FOLDER` und `IMAGE_ROOT` prüfen. Voreingestellt sind die drei tatsächlich im ersten Lauf verwendeten Bilder `05026.png`, `05563.png`, `05960.png` aus dem vorhandenen Ordner `daten/05000`. Eigene drei quadratische ausgerichtete Porträts sind möglich.
2. In allen fünf Notebooks denselben `PROJECT_FOLDER`, `EXPERIMENT_NAME`, dieselben Bildnamen und dieselbe Notebookfassung verwenden.
3. Alle Zellen ausführen. Nach der einmaligen automatischen Installations-Neustartphase noch einmal alle Zellen ausführen.

Der erste Lauf speichert Originale in 512×512, Gesichtslandmarken und neun Masken unter `PROJECT_FOLDER/cache/evaluation/methods/EXPERIMENT_NAME/shared/`. Version 2 verwendet wie `MaskProvider` im Prototyp einen 2 Pixel weichen inneren Rand; die erlaubte Fläche wird nicht erweitert. Weitere Läufe laden exakt diese Eingaben und prüfen die Hashes. Die Vorschau zeigt Originale und Masken vor der Modellzelle. Die ursprünglichen Bilddateien bleiben unverändert.

Jeder Modelllauf erhält einen neuen Ordner und ein eigenes ZIP unter `.../runs/`. Ergebnisse und Fehler werden nach jeder Zelle des Vergleichs gesichert. Ein CUDA-Speicherabbruch stoppt den Lauf; bereits erzeugte Bilder bleiben erhalten. Nicht ausgeführte Zellen erhalten kein scheinbares Ergebnisbild.

## Speicher und Checkpoints

- Gewichte liegen standardmäßig lokal unter `/content/model-cache`; Bilder und Ergebnisse liegen auf Drive.
- SDXL bleibt mit `SDXL_CPU_OFFLOAD=False` allein auf der GPU. `True` ist ein ausdrücklich wählbares anderes Speicherprofil; die Einstellung wird protokolliert.
- SDXL verwendet intern 1024 Pixel. Für den Bart gilt der vorhandene Prototyp-Gesichtsausschnitt mit `region='beard'`, `operation='add_beard'`; bei Nase/Lippen wird das gemeinsame Original für die Inferenz auf 1024 vergrößert. Die Vergleichsausgabe bleibt bei 512 Pixeln. Gemeinsame englische Prompts und Seed bleiben gleich; Schritte, Guidance, Stärke und Negativprompt entsprechen dem Prototyp-Bartprofil. Der Negativprompt enthält kein pauschales `changed facial features`, das einer gewünschten Formänderung widerspricht. `request.json` dokumentiert tatsächliche Inferenzgröße, Ausschnitt und Parameter. Die höhere interne Auflösung ist kein Wiederherstellen verlorener Originaldetails und garantiert keine präzise Geometrie.
- FLUX verwendet ausdrücklich `FLUX_QUANTIZATION='nf4'`. T5 berechnet zuerst alle drei Prompts, wird freigegeben, danach wird der quantisierte Bildtransformer geladen. `full` ist eine bewusste Alternative für eine entsprechend größere Laufzeit. Es gibt keinen stillen Profilwechsel. Die [Diffusers-Dokumentation](https://huggingface.co/docs/diffusers/v0.36.0/en/quantization/bitsandbytes) beschreibt NF4 für Transformer und Textencoder.
- Für FLUX den Modellzugriff im eigenen Hugging-Face-Konto freigeben und `HF_TOKEN` in den Colab-Secrets setzen oder eine vorhandene Anmeldung verwenden. Der Token wird nicht in die Ergebnisse geschrieben.
- MaskGAN braucht den eigenen Checkpoint. `MASKGAN_CHECKPOINT=''` sucht in üblichen Projekt-/Cachepfaden, einschließlich `data/maskgan/checkpoints/label2face_512p/latest_net_G.pth`. Wird nichts gefunden, öffnet `MASKGAN_UPLOAD_IF_MISSING=True` eine Dateiauswahl für die vorhandene lokale `.pth` oder `maskgan_checkpoints.zip`. Das ZIP wird ausschließlich auf die Generator-Datei reduziert und im lokalen Cache wiederverwendet; kein Training oder Gewichtsdownload. Für andere Drive-Ordner den tatsächlichen Pfad ausdrücklich setzen. Mehrere Kandidaten benötigen eine eindeutige Auswahl. Globale und lokale Ergebnisse verwenden denselben geladenen Generator.
- Die tatsächliche Hugging-Face-Revision bzw. MaskGAN-Dateiprüfsumme, Quantisierung und Laufzeitpakete werden gespeichert. Die neue GPU-Ausführung dieser Evaluationsnotebooks steht noch aus; die Trennung allein garantiert nicht, dass jedes Profil auf jeder GPU passt.

## FLUX: fehlender Modellzugriff / HF_TOKEN

Ein Fehler `Cannot access gated repo` entsteht vor der Bildgenerierung. Für [FLUX Kontext](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) und [FLUX Fill](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) auf der jeweiligen Modellseite mit dem eigenen Konto die Zugangsbedingungen bestätigen. Danach unter [Access Tokens](https://huggingface.co/settings/tokens) einen Token mit Leserecht für das Modell erstellen. In Colab links über das Schlüsselsymbol als `HF_TOKEN` speichern und den Notebookzugriff aktivieren. Freigabe und Token müssen zum selben Konto gehören. Ein Token allein erteilt keine Modellfreigabe; siehe [Hugging-Face-Dokumentation](https://huggingface.co/docs/hub/models-gated).

Die zusätzlichen Varianten [Kontext mit Anmeldung](notebooks/methods_flux_kontext_login_colab.ipynb) und [Fill mit Anmeldung](notebooks/methods_flux_fill_login_colab.ipynb) prüfen den Zugriff vor dem Laden. Fehlt der Secret, kann der Token verdeckt eingegeben werden. Ein Fehler benennt Modellfreigabe und Leserecht, ohne einen Modelllauf zu starten. Bei `ALLOW_MODEL_DOWNLOAD=False` wird keine Online-Anmeldung verlangt. Token werden nicht ausgegeben oder in Ergebnisse geschrieben.

Diese beiden Kopien behalten das eingefrorene Quellpaket und die Modellzelle bytegleich bei. Die Änderung der Anmeldeoberfläche erzeugt daher keine neue Versuchsbedingung. Reproduzierbar mit `python -m evaluation.notebooks.prepare_hf_login_notebooks`.

## Optionale T4-Präzisionsdiagnose

[t4_precision_check_colab.ipynb](notebooks/t4_precision_check_colab.ipynb) prüft
FP16 und BF16 mit kleinen Matrixmultiplikationen. Es benötigt weder Drive noch
Anmeldung oder Modellgewichte und verändert keine Modellkonfiguration.
Der [gespeicherte Diagnosebericht](reports/methods-comparison-20261218/t4-precision-report.json)
ist eine synthetische Messung; daraus folgt keine entsprechende Beschleunigung
eines vollständigen FLUX-Laufs. Das Notebook lässt sich mit
`python -m evaluation.notebooks.prepare_t4_precision_notebook` neu erzeugen.

## Gemeinsame Bildtabelle

Nach den Modellläufen das [Vergleichsnotebook](notebooks/methods_comparison_colab.ipynb) ausführen. Hier genügt eine CPU-Laufzeit. Nur `PROJECT_FOLDER` und `EXPERIMENT_NAME` müssen zu den Läufen passen; es wird kein Bildmodell geladen.

Die Tabelle hat je Eingangsbild drei Prompt-Zeilen und diese Spalten:

| Wunsch | Original | Warping | MaskGAN global | MaskGAN lokal | SDXL | FLUX Fill | FLUX Kontext |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Nase breiter | Original | Ergebnis | Ergebnis | Ergebnis | Ergebnis | Ergebnis | Ergebnis |
| Lippen voller | Original | Ergebnis | Ergebnis | Ergebnis | Ergebnis | Ergebnis | Ergebnis |
| Vollbart | Original | N/A | N/A | N/A | Ergebnis | Ergebnis | Ergebnis |

Die obige Tabelle beschreibt das Layout und enthält keine gemessenen Modellresultate. Fehlende oder fehlgeschlagene Läufe sind in der echten Ausgabe ausdrücklich beschriftet. Der Sammler verwendet pro Modell den neuesten Lauf, einschließlich eines fehlgeschlagenen Laufs; er versteckt einen Fehler nicht durch Rückgriff auf einen älteren Erfolg. Unterschiedliche Quellversionen oder veränderte Eingaben werden abgelehnt.

Das Ergebnis-ZIP enthält:

- Drei Bildmatrizen als PNG und PDF: eine pro Eingangsbild, jeweils drei Zeilen.
- Eine eigenständig im Browser öffnende `index.html` mit Bildtabelle.
- Die Originale, Masken und Ergebnis-PNGs in voller Vergleichsauflösung für eigene Posterlayouts.
- `results.csv` mit Status, Bearbeitungszeit und Pixelunterschieden.
- `selection.json`, das die konkret ausgewählten Modellläufe, Checkpoints, Quantisierung und Hardware dokumentiert.

Jeder Tabellenexport erhält einen eigenen Zeitstempel unter `.../comparisons/`. Die Modell-ZIPs und vorherigen Tabellen bleiben erhalten.

## Den Vergleich richtig lesen

Warping und MaskGAN erhalten feste geometrische Aufträge anstelle eines Sprachmodells. Warping und MaskGAN können keinen neuen Vollbart erzeugen; das ist eine Fähigkeitsgrenze und wird als N/A ausgewiesen. MaskGAN bleibt beim gespeicherten Generator deterministisch; der Seed ist kein zusätzlicher Stilregler.

SDXL und FLUX Fill verwenden dieselbe lokale Vergleichsmaske mit anschließendem Zusammensetzen. MaskGAN lokal setzt ebenfalls nur den maskierten Bereich ein; MaskGAN global und FLUX Kontext bearbeiten das ganze Bild. Bei Kontext wird die Maske nur für die nachträgliche Messung genutzt. Außerhalb der Maske unveränderte Pixel sind bei zusammengesetzten Varianten konstruktionsbedingt und keine automatische Qualitätsauszeichnung.

Der numerische Seed ist überall 42, erzeugt aber zwischen unterschiedlichen Modellfamilien nicht dieselben Zufallszustände oder dieselbe visuelle Stärke. Unterschiedliche Modellfamilien behalten ihre dokumentierten Inferenzparameter: SDXL 25 Schritte, Guidance 7,5; FLUX 50 Schritte, Fill Guidance 30 und Kontext 2,5. Das ist ein Vergleich der vorhandenen Ansätze, kein Versuch mit identischen inneren Modellparametern.

Für die qualitative Bildtabelle beurteilen: gewünschte Änderung erkennbar, andere Gesichtseigenschaften erhalten, sichtbare Artefakte. Die Pixelmaße allein messen diese drei Kriterien nicht. Bearbeitungszeit enthält die methodische Vorbereitung pro Bild, beispielsweise MaskGAN-Segmentierung, aber nicht das vorgezogene Laden des Hauptmodells.

Die früheren optionalen Kontur-, Dialogsequenz- und Referenzversuche bleiben im [erweiterten Methoden-Notebook](notebooks/methods_advanced_colab.ipynb) verfügbar.
