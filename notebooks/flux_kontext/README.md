# FLUX.1 Kontext: Aufbau und Diagnoseentscheidungen

Stand: 8. November 2026. Einstieg:
[flux_kontext_diagnostics.ipynb](flux_kontext_diagnostics.ipynb).

## Struktur

Wie beim Inpainting liegt wiederverwendbarer Modellcode unter `src` und die
interaktive Versuchssteuerung unter `notebooks`:

```text
src/kontext/
  kontext_utils.py            # Loader und wiederverwendbarer FluxKontextEditor
  diagnostic_config.json     # Editieranweisungen und Vergleichseinstellungen
  prepare_colab_bundle.py    # Bild + Hilfscode + Konfiguration für Remote-Kernel
  edit_image.py              # Einzelbild-Aufruf für lokale Versuche
notebooks/flux_kontext/
  README.md
  flux_kontext_diagnostics.ipynb
data/flux_kontext_results/    # Wird beim lokalen Generieren angelegt
```

Kontext bekommt eine eigene Schnittstelle, weil es Bild und Editierprompt statt
Bild, Maske und Inpainting-Prompt verwendet. Die vorhandenen Funktionen
`load_image` und `plot_comparison` werden aus `src/inpainting/inpainting_utils.py`
importiert. Das Bundle enthält deshalb auch diese Datei, lädt aber kein Fill-Modell.
Die bisherigen Fill-Utilities werden nicht umgebaut.

## Modell und vorhandenes Paket

Modell: **`black-forest-labs/FLUX.1-Kontext-dev`**, Pipeline:
**`diffusers.FluxKontextPipeline`**. `dev` ist die hier gewählte herunterladbare
Kontext-Variante; kein FLUX.1-dev, Fill, Kontext-pro oder Kontext-max.

Lokal ist Diffusers **0.39.0** installiert und enthält bereits die Kontext-Pipeline.
**Bibliothekscode und Modellgewichte sind getrennt.** Die Installation von Diffusers
oder der Download von Fill enthält nicht automatisch die Kontext-Gewichte.
Im geprüften Standard-HF-Cache wurden keine Kontext-Gewichte gefunden; manuelle
Downloadorte sind damit nicht ausgeschlossen. Hier wurden keine Gewichte geladen.

Das Notebook lädt den Kontext-Checkpoint beim ersten Modelllauf und verwendet
danach den Hugging-Face-Cache. Zuvor den Zugriff auf genau diesen Checkpoint im
HF-Konto freischalten. Der Read-Token wird verdeckt eingegeben und nicht in
Ergebnisdateien gespeichert. `local_files_only=True` im lokalen Loader erlaubt
ausschließlich bereits vollständig vorhandene Cache-Dateien.

## Vergleichsentscheidungen

Referenz: [flux_nose_diagnostics.ipynb](../flux_nose_diagnostics.ipynb).

| Faktor | Fill | Kontext | Entscheidung |
| --- | --- | --- | --- |
| Gesicht | `05555.png` | identisch | Konstante Eingabe |
| Arbeitsbild | längste Seite 512, Vielfache von 16 | dieselbe Resize-Regel | Gleiche übergebene Bildpixel |
| Prompts | beschreibend | direkte Editieranweisungen (v2) | Gezielter Folgeversuch; Kontrollprompt unverändert |
| Seeds | 42 und 31415 | 42 und 31415 | Geordnetes Vergleichsdesign |
| Schritte | 50 | 50 | Zunächst konstant |
| Textlänge | 256 | 256 | Zunächst konstant |
| Guidance | 30 | **2.5** | Kontext-Modellkartenbeispiel; modellabhängiger Parameter |
| Modellmaske | Basismaske / optional Rechteck | **keine** | Kein Maskeneingang in dieser Kontext-Pipeline |
| Nachbearbeitung | Rohbild + maskiertes Compositing | **Rohbild ohne Compositing** | Alle Modelländerungen sichtbar halten |
| Speicherstrategie | getrennte Text-/Bildphasen, NF4 | dieselbe Grundstrategie | Versuch für begrenzten Colab-Speicher |

Die erste Kontext-Reihe verwendete die Fill-Prompts wortgleich. Sichtbar war
keine überzeugende schmal/breit-Änderung. Deshalb verwendet die zweite Reihe
(`prompt_variant: edit_instructions_v2`) direkte Editieranweisungen:

- `narrow`: `Make the person's nose noticeably narrower. Reduce the width of the nasal bridge and nostrils. Keep the rest of the image unchanged.`
- `broad`: `Make the person's nose noticeably wider. Increase the width of the nasal bridge and nostrils. Keep the rest of the image unchanged.`
- `clown`: `A realistic portrait of the same person wearing a bright red, round foam clown nose over the nose. The clown nose is clearly visible and saturated red.`

Nur die schmal/breit-Prompts ändern sich; Bild, Seeds, Schritte, Guidance,
Textlänge, Auflösung und Clownnasen-Kontrollprompt bleiben gleich. Vier Basisbilder
und optional zwei Kontrollbilder. Der ursprüngliche ausgeführte Versuch ist in
[flux_kontext_descriptive_baseline.ipynb](flux_kontext_descriptive_baseline.ipynb)
erhalten. Das aktive Diagnosenotebook hat für den neuen Lauf leere Ausgaben.

Für den neuen Versuch das aktualisierte Bundle hochladen und Phase A und B erneut
ausführen. Der Embedding-Cache muss zu den neuen Texten passen. Settings speichern
die Promptvariante und die tatsächlichen Prompttexte.

### Brauchen wir dieselben Seeds?

Technisch nein. Für diesen Vergleich verwenden wir sie trotzdem. Vor **jedem**
Aufruf entsteht ein neuer CPU-Generator mit dem jeweiligen Seed. So beginnt jedes
schmal/breit-Paar beim gleichen Generatorzustand. Ein weiterverwendeter Generator
würde seinen Zustand ändern.

Zwischen Fill und Kontext garantiert derselbe Seed weder identische Latents noch
vergleichbare Ergebnisse: Architektur, Bildkonditionierung und Reihenfolge der
Zufallsziehungen können sich unterscheiden. Auch über Hardware, Paketversionen
und Quantisierung hinweg sind bitgenaue Ergebnisse nicht garantiert. Zwei Seeds
sind eine erste Diagnose, keine statistisch belastbare Auswertung.

### Auflösung und Interpretation

Diffusers 0.39.0 kann das Kontext-Referenzbild intern auf bevorzugte Auflösungen
um etwa einen Megapixel skalieren. Nur `width`/`height` reichen nicht: Der Editor
setzt zusätzlich **`_auto_resize=False` und `max_area=width*height`**. Dadurch
bleiben Referenzbild und Ausgabe auf der kontrollierten Arbeitsgröße. Der private
Parameter ist versionsabhängig; bei Updates erneut prüfen.

512 Pixel dienen dem sparsamen Vergleich zu Fill und können die Kontext-Qualität
beeinträchtigen. Ein späterer 1024-Pixel-Test ist eine eigene Reihe. Guidance 30
wird nicht blind übernommen; 2.5 folgt dem Kontext-Modellkartenbeispiel. Dies ist
ein Vergleich zweier Modell-Workflows, kein reiner Austausch der Gewichte.

Kontext darf das gesamte Bild ändern. Originalpixel außerhalb der Nase werden
nicht technisch garantiert. Mit Fill **Rohbild gegen Rohbild** vergleichen:
Fill-Finalbilder besitzen durch Compositing einen künstlich unveränderten
Hintergrund. Eine Nasenmaske kann später als Auswertungsregion dienen, steuert
aber nicht die Kontext-Pipeline. Identität, Augen, Mund, Haare und Hintergrund
ebenfalls bewerten. Die Rechteckmaskenstufe entfällt bei Kontext.

## Notebook ausführen

1. Im lokalen Projektverzeichnis das Bundle erstellen:

   ```sh
   uv run python -m src.kontext.prepare_colab_bundle
   ```

   Ausgabe: `notebooks/flux_kontext/flux_kontext_inputs_05555.zip`. Enthält Bild,
   aktuellen Hilfscode und Konfiguration, keine Maske und keine Gewichte.
   Nach Code-/Konfigurationsänderungen neu erstellen und hochladen.

2. Notebook öffnen und CUDA-Kernel verbinden. Installation wie im Fill-Notebook:
   Diffusers 0.39.0, Transformers 4.57.6, Accelerate >=1.10,<2 und BitsAndBytes
   >=0.48,<1. Nach Installation bei bereits importierten Paketen Kernel neu starten.
   Colabs vorhandenes CUDA-PyTorch wird nicht absichtlich ersetzt.
3. GPU-Diagnose ausführen. Für Remote-Kernel `USE_UPLOAD=True`, ZIP im Widget
   auswählen und erst nach Upload fortfahren. Lokal `USE_UPLOAD=False` lassen.
4. Arbeitsbild und Parameter prüfen, HF-Token eingeben.
5. Phase A berechnet neue Embeddings aus den Kontext-Textencodern und gibt diese
   frei. Phase B prüft Modell-/Promptzuordnung und endliche, unterschiedliche
   Embeddings, dann lädt sie Kontext-Transformer und VAE. Kein Fill-Embedding-Cache.
6. Basisreihe ausführen. Optional `RUN_CONTROL_TEST=True` für die rote Clownnase.
   Bei Wiederholung neuen Stufennamen oder neues Laufverzeichnis verwenden;
   vorhandene Stufen werden nicht überschrieben.
7. Ergebnis-ZIP herunterladen, bevor die Remote-VM beendet wird.

Gespeichert werden Original, Arbeitsbild, Embedding-Audit, Rohbilder,
Vergleichsgrafiken, Settings und Laufzeit-/GPU-Speicherprotokoll. Settings enthalten
Bild-Hashes, Modell-ID, Scheduler-Konfiguration, Prompts, Seeds, Auflösung,
Guidance, Schritte, Datentyp, Quantisierung, GPU und Paketversionen. Ohne gepinnte
HF-Revision sind historische Gewichtsstände nicht garantiert reproduzierbar.

T5 und Transformer werden separat in NF4 geladen und bleiben während ihrer Phase
auf CUDA. BF16 wird bei Unterstützung verwendet, sonst FP16 (z. B. T4). Der VAE
nutzt Tiling/Slicing. Kontext benötigt zusätzliche Bildtokens; ein erfolgreicher
Fill-Lauf beweist daher nicht, dass Kontext in denselben VRAM passt. Bei OOM
Speicherbericht prüfen, größere GPU verwenden oder Auflösung bewusst ändern.
Quantisierung/FP16 weichen von der BF16-Referenz ab. Ein vollständiger T4-/GPU-Lauf
wurde hier nicht durchgeführt.

## Lokale Utilities

```python
from src.kontext.kontext_utils import FluxKontextEditor

# Unquantisiert; benötigt genug RAM/VRAM und vorhandenen Modellzugriff.
editor = FluxKontextEditor(device="cuda", cpu_offload=True)
# Bildbreite und -höhe müssen Vielfache von 16 sein.
result = editor.edit("data/segmentation_test/05555.png", "Make the nose narrower.")
```

Der Editor lädt einmal, akzeptiert alternativ eine geladene Pipeline
(`pipeline=...`) und speichert nichts automatisch. Die CLI bereitet die Größe auf:

```sh
uv run python -m src.kontext.edit_image --prompt "Make the nose narrower." --device cuda --cpu-offload
```

Die CLI nutzt den **unquantisierten** Loader. Für den NF4-Versuch das Notebook
verwenden. CLI-Ausgaben bekommen ein Zeitstempelverzeichnis unter
`data/flux_kontext_results/`.

## Validierung und Quellen

```sh
uv run python -m unittest discover -s tests -v
```

Die Kontext-Tests verwenden simulierte Pipelines ohne Gewichte. Sie prüfen Seeds,
fehlende Maskierung/Compositing, explizite Auflösung, Embedding-Eingabe,
Bundle-Inhalt sowie unveränderten Kontrollprompt und Vergleichsparameter. Notebook-Codezellen werden
ohne Modellaufrufe auf Syntax geprüft. GPU-Inferenz und Qualitätsbewertung stehen aus.

- [Offizielle Kontext-Modellkarte](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)
- [Kontext-Pipeline in Diffusers 0.39.0](https://github.com/huggingface/diffusers/blob/v0.39.0/src/diffusers/pipelines/flux/pipeline_flux_kontext.py)
- [Diffusers: Seeds und Reproduzierbarkeit](https://huggingface.co/docs/diffusers/using-diffusers/reusing_seeds)
