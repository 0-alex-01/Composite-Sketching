# Hardware, Modellgewichte und Caches

Lauf vom 12.12.2026. Maschinenlesbarer Befund: `.cache/final-validation/runtime.json`; Zusatzprüfung: `hardware-details.json` im selben Ordner. Kein großer Gewichtedownload und keine Kopie großer Gewichte wurde ausgeführt.

## Effektive Pfade

- HF: `C:/Users/amols/.cache/huggingface/hub`. Keine Umgebungsvariable überschreibt diesen effektiven Pfad. `scan_cache_dir()` meldet, dass der Ordner nicht existiert; es gibt dort keine nutzbaren Snapshots.
- Torch: `torch.hub.get_dir()` ergibt `C:/Users/amols/.cache/torch/hub`. Die unten genannten Parser werden direkt dort gefunden.
- Repository: `checkpoints/`, `weights/`, `models/` wurden geprüft; dort keine zusätzlichen Gewichte. Der MaskGAN-Generator liegt stattdessen unter `data/maskgan/checkpoints/`.
- GGUF: `.cache/llm/`; MediaPipe: `src/landmarks/models/`; Bartdetektor: `.cache/beard-segmentation/`.
- Modell-/Checkpoint-Zeilen sämtlicher vorhandenen Notebooks sind in `runtime.json` inventarisiert. Ein Colab-Modellname im Notebook bedeutet keine lokale Gewichtedatei.

## Lokal vorhanden

| Datei / Aufgabe | Bytes | Prüfung dieses Laufs |
|---|---:|---|
| Qwen2.5-1.5B Q4_K_M GGUF | 1.117.320.736 | Größe und SHA-256 korrekt; neue Inferenz wegen freiem RAM übersprungen |
| Qwen3-4B-Instruct-2507 Q4_K_M GGUF | 2.497.280.736 | Größe und SHA-256 korrekt; neue Inferenz wegen freiem RAM übersprungen |
| MediaPipe `face_landmarker.task` | 3.758.596 | SHA-256 korrekt; echte Inferenz auf FFHQ ausgeführt |
| FACER/FaRL CelebM-Parser | 646.629.586 | Gefunden; nicht neu geladen |
| FACER/FaRL LaPa-Parser | 646.604.126 | Gefunden; nicht neu geladen |
| RetinaFace `mobilenet0.25_Final.pth` | 1.789.735 | Gefunden; nicht neu geladen |
| EfficientNet B0 | 21.444.401 | Gefunden; kein neuer Anwendungsnachweis |
| MaskGAN `latest_net_G.pth` | 358.896.059 | Gefunden; kein sicherer Lauf bei aktueller RAM-Belegung |
| Bart-/Haar-YOLO | 92.276.690 | Gefunden; keine neue echte Inferenz |

In den untersuchten Ausführungscaches wurden keine `.incomplete`, `.download`, `.part` oder leeren Gewichtedateien gefunden. Für Dateien ohne bekannte Referenzprüfsumme ist „gefunden“ kein vollständiger Integritätsnachweis. Ein historischer Arbeitscache enthält zusätzlich eine kleine MediaPipe-Kopie; sie wurde nicht als neue Provisionierung benutzt.

Die beiden FaRL-Parser sind **keine austauschbaren Text-Bild-Checkpoints**. Ihnen fehlt die hier benötigte Textencoder-Schnittstelle. Es wird deshalb kein Gesichtserkennungs- oder Segmentierungsmodell als scheinbarer Retrieval-Ersatz verwendet.

## Lokal fehlend

| Modellfamilie | Lokale Gewichte | Vorbereitung |
|---|---|---|
| CLIP / FaRL FaceCLIP / FLIP | fehlen | Vorhandenes Vergleichsnotebook aktualisiert; Standardbetrieb ohne implizite Downloads |
| SigLIP2 | fehlen | Neuer HF-Adapter, inkrementeller Index, deutscher Suchdienst und Colab-Notebook |
| Qwen3-14B | fehlen | Bestehende NF4-Konfiguration und neuer 62-Fälle-Colab-Vergleich |
| SDXL Inpainting | fehlen | Bestehender GPU-Dienst plus neue 3-/5-Kandidatenwahl im Studio |
| FLUX Fill / Kontext | fehlen | Vorhandene Diagnose-Notebooks und gemeinsame Vergleichsadapter |

Die lokale Größe fehlender Modelle ist jeweils 0 Bytes; ihre Downloadgrößen wurden hier nicht gemessen. Keine erfundenen Speicher- oder Laufzeitwerte. Die Modellkarten und bestehenden Notebookkonfigurationen liefern die jeweiligen Voraussetzungen.

## Ressourcenentscheidung

Hauptumgebung: Python 3.12.13, Torch 2.14.1+cpu, kein CUDA-Backend. Rund 8 GB physischer RAM, während der Prüfungen typischerweise nur etwa 0,8–1,1 GB verfügbar. CPU: Intel Core i3-1115G4, zwei Kerne/vier logische Prozessoren. WMI/CIM-Abfragen für Videocontroller wurden vom System verweigert; physischer GPU-Typ und VRAM sind damit nicht belastbar bestimmt. Aus dem CPU-Torch-Build folgt keine Aussage über das Vorhandensein einer integrierten Grafik.

Der Code prüft freien RAM vor Qwen, FACER und Text-Bild-Modellen; CUDA-Modelle prüfen außerdem die CUDA-Verfügbarkeit. Die Untergrenzen sind konservative Ausführungsregeln, keine gemessenen garantierten Spitzenverbräuche. Modelle bleiben verzögert geladen. Der Suchencoder wird nach lokaler Startbildwahl freigegeben; der Editor hält nur wenige bildgebundene Landmarkenergebnisse vor.

Die vorhandene GGUF-Datei wird direkt mit mmap genutzt, wenn die optionale lokale Inferenz ausreichend freien RAM findet. HF-Snapshots werden direkt aufgelöst. FaRL initialisiert seinen Text-Bild-Checkpoint ohne unnötigen vorangehenden CLIP-Basisdownload und lädt die Originaltensoren nach FP32-Konvertierung erneut strikt. Das vermeidet einen unbeabsichtigten FP16-Rundungsschritt aus dem [offiziellen CLIP-Konstruktor](https://github.com/openai/CLIP/blob/a1d071733d7111c9c014f024669f959182114e33/clip/model.py). Große GPU-Vergleiche gehören in eine passende Colab-Laufzeit; für begrenzten VRAM die bestehenden quantisierten FLUX-Notebooks nutzen.

Primärquellen: [SigLIP2-Modellkarte](https://huggingface.co/google/siglip2-base-patch16-224), [SigLIP2-Verarbeitung und max-length-Padding](https://huggingface.co/docs/transformers/model_doc/siglip2), [MaskGAN-Originalimplementierung](https://github.com/switchablenorms/CelebAMask-HQ), [SDXL-Inpainting-Modellkarte](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1). Diese Quellen begründen Adapter-/Eingabeentscheidungen, nicht eine neue gemessene Modellrangfolge.
# Ergänzung: auswählbare Colab-Profile

Der Folgeauftrag hat keine weiteren Gewichte lokal heruntergeladen. Die bisherige Bestandsaufnahme unten bleibt gültig. Für neue Colab-Läufe sind diese festgehaltenen Profile integriert; die Größen-/Speichergrenzen sind Vorprüfungen und keine neuen Inferenzmessungen:

| Profil | HF-Modell | fixierte Revision |
|---|---|---|
| qwen2.5-1.5b | Qwen/Qwen2.5-1.5B-Instruct | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| qwen3-4b | Qwen/Qwen3-4B-Instruct-2507 | `cdbee75f17c01a7cc42f958dc650907174af0554` |
| qwen3-14b | Qwen/Qwen3-14B | `40c069824f4251a91eefaf281ebe4c544efd3e18` |

Die [offizielle Qwen2.5-Historie](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/commits/main) und [offizielle Qwen3-4B-Metadaten](https://huggingface.co/api/models/Qwen/Qwen3-4B-Instruct-2507) liefern die ergänzten Revisionen. Quantisierte lokale GGUFs werden nicht mit den ursprünglichen HF-Gewichten gleichgesetzt. Der gemeinsame Vergleich verwendet NF4/FP16 mit demselben aktuellen Vertrag. `ModelPool` hält Retrieval/Qwen/SDXL exklusiv. Der große Modellcache ist im vollständigen Colab-Notebook getrennt vom privaten Daten-/Ergebniscache konfigurierbar.

Optional neu: MediaPipe `hand_landmarker.task` v1 (nicht lokal heruntergeladen); tatsächliche SHA-256 wird beim Laden aufgezeichnet. FACER-Sichtbarkeit nutzt die bereits inventarisierten CelebM-/RetinaFace-Gewichte und prüft sie vor der optionalen Initialisierung. Große Downloads bleiben in den neuen Colab-Einstiegen bis zur bewussten Aktivierung ausgeschaltet.
