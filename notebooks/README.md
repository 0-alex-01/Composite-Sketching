# FLUX Fill: Modellwahl, Diagnose und Speicheroptimierung

Stand: 2. November 2026. Einstieg: [flux_live_colab.ipynb](flux_live_colab.ipynb).

Für den gedanklichen Einstieg: [FLUX verstehen](README_FLUX_VERSTEHEN.md) erklärt
Downloads, Cache, RAM/VRAM, die beiden Ladephasen und mögliche Laufzeitgewinne.

## Aufgabe und Modellentscheidung

Das Projekt verändert einzelne Gesichtsmerkmale anhand einer Segmentierungsmaske
und eines Textprompts. Verwendet wird das vortrainierte
`black-forest-labs/FLUX.1-Fill-dev` mit Diffusers `FluxFillPipeline`.
Fill ist die auf Inpainting und Outpainting ausgelegte FLUX-Variante. Ein allgemeines
Text-to-Image-Modell wie FLUX.1-dev oder schnell ist kein direkter Ersatz für diesen
maskengesteuerten Ablauf. Es findet kein Training oder Fine-Tuning statt.

FLUX verwendet einen Diffusionstransformer für die Bildgenerierung, CLIP und T5
für die Textrepräsentation sowie einen VAE für die Bild-/Latent-Umwandlung.
Die Modellwahl ermöglicht maskengesteuerte Bearbeitung, ist aber speicherintensiv.
Eine bessere Ergebnisqualität gegenüber kleineren Modellen wurde im Projekt nicht
experimentell nachgewiesen. Auch Identitätserhalt wird nicht garantiert.
Modellzugriff und Nutzung unterliegen der Modellkarte und der dortigen Lizenz.

Facer/FaRL (`farl/celebm/448`) liefert die Segmentierung. Klasse 10 bezeichnet
im hier verwendeten Parser die Nase. Klassenmasken werden explizit auf die
gewünschten Klassen reduziert; weiß bedeutet ersetzen. Bild und Maske müssen
anfangs dieselbe Größe haben. Abschließendes PIL-Compositing erhält die Pixel
außerhalb der Maske exakt in der verwendeten Arbeitsauflösung, nicht in der
ursprünglichen Bildauflösung.

## Beobachtete Umgebung und Absturz

Der Kernel lief auf einem entfernten Colab-Server, nicht auf dem Laptop.
Die 8 GB Laptop-RAM begrenzen daher nicht den Modellprozess auf Colab.
Gespeicherte Diagnose nach dem Neustart:

| Ressource | Beobachtung |
| --- | --- |
| CPU-RAM | 12 GiB insgesamt, etwa 11 GiB verfügbar |
| Swap | keiner |
| GPU | Tesla T4, 15.360 MiB VRAM, etwa 107 MiB belegt |
| Festplatte | 38,6 GiB frei |
| Hugging-Face-Cache | FLUX-Verzeichnis vorhanden; Vollständigkeit nicht geprüft |
| Laufzeitdialog | T4 verfügbar; keine High-RAM-Auswahl angezeigt |

Der alte Versuch brach beim Laden der Transformer-Checkpoint-Shards ab.
Das VS-Code-Protokoll meldet um 11:15:37 eine abgebrochene Ausführungsanfrage,
aber keinen konkreten OOM-Killer-Eintrag. CPU-RAM-Mangel ist eine plausible
Arbeitshypothese, keine bewiesene Ursache. Frühere WebSocket-/Widget-Probleme
zeigen zusätzlich Verbindungsprobleme. `gc is not defined` nach dem Abbruch
ist ein fehlender Import im neuen Kernel und erklärt nicht den ersten Absturz.

## Optimierungsentscheidungen

| Maßnahme | Grund und Grenze |
| --- | --- |
| NF4, 4 Bit, Double Quantization für T5 und Transformer | Reduziert die gehaltenen Gewichte; Download und Lade-Spitzen bleiben größer. Keine vorquantisierten Checkpoints. |
| Getrennte Text- und Bildphasen | T5 und CLIP werden vor dem Transformer vollständig freigegeben; verhindert ihre gleichzeitige Speicherbelegung. |
| Prompt-Embeddings auf CPU und als `.pt` | Kleine Zwischenrepräsentation wird wiederverwendet; Textencoder sind bei der Bildgenerierung nicht nötig. |
| Transformer direkt auf CUDA | Keine explizite Verschiebung des großen Transformers in den knappen CPU-RAM. Das Laden benötigt weiterhin CPU-RAM. |
| Kein Model-CPU-Offloading im neuen Ablauf | Der alte Ablauf hielt T5 auf CPU und lud dann den Transformer. Jetzt bleiben nur Transformer und VAE für die Bildphase auf GPU. Das erhöht deren gleichzeitigen VRAM-Bedarf. |
| FP16 auf T4 | T4 besitzt keine native BF16-Unterstützung. BF16 nur bei geeigneter neuerer GPU; FP16 kann Qualität/Numerik beeinflussen. |
| 256 T5-Tokens | Begrenzter Startwert für kurze Prompts, geringere Textaktivierungen; lange Prompts können abgeschnitten werden. |
| Maximal 512 Pixel, Vielfache von 16 | Weniger Bildtokens und Aktivierungen; Bild und Maske gemeinsam skalieren. 384 ist eine mögliche VRAM-Notlösung. |
| 20 Schritte, Guidance 30 | Kurzer Probelauf; weniger Schritte sparen primär Zeit, nicht den Speicher für Modellgewichte. 40–50 Schritte erst nach erfolgreichem Test. |
| VAE-Tiling und Slicing | Begrenzt Decodieraktivierungen; Slicing hilft bei einem einzelnen Bild möglicherweise kaum. |
| `low_cpu_mem_usage=True` | Vermeidet unnötige Ladebelegung, garantiert keine feste Speicherobergrenze. |
| Garbage Collection, CUDA-Cache leeren, optional `malloc_trim` | Gibt unreferenzierte Objekte bzw. freie Speicherblöcke frei; ersetzt keine ausreichende Kapazität. |
| Phasenbezogene Speicherberichte | Zeigt CPU-RAM, freien VRAM und, falls zugänglich, cgroup-Speicherereignisse/-limit. Hilft beim Eingrenzen eines weiteren Abbruchs. |

Der grundlegende lokale `FluxInpainter`-Standardloader bleibt unquantisiert und
ist kein speichersparender T4-Einstieg. Der neue Ablauf gilt für dieses Notebook.
Es gibt keine Zusage, dass FLUX Fill in 12 GiB RAM und 15 GiB VRAM vollständig
läuft: Insbesondere die einzelne Transformer-Ladephase kann weiterhin scheitern.

## Ablauf für den nächsten Versuch

1. Notebookänderungen in VS Code neu laden; vor dem Verwerfen eigener Änderungen
   gegebenenfalls eine Kopie speichern. Bestehende Colab-VM möglichst behalten.
2. Kernel neu starten, um alte Modellreferenzen zu entfernen. Nicht die gesamte
   Laufzeit löschen: deren Cache und Arbeitsdateien könnten dadurch verschwinden.
3. Installationszelle ausführen, falls Pakete fehlen. Falls bereits Bibliotheken
   importiert waren, danach Kernel neu starten und ab den Diagnosezellen fortfahren.
4. Diagnose und Einrichtung ausführen. Auf der T4 muss `torch.float16` erscheinen.
   Derzeit etwa 11 GiB verfügbarer CPU-RAM ist ein Ausgangswert, keine Freigabegarantie.
5. ZIP hochladen und entpacken, dann Maske/Vorschau ausführen. Nicht mit „Run All“
   über den notwendigen Upload hinweggehen.
6. Hugging-Face-Token verdeckt eingeben. Modellbedingungen zuvor akzeptieren.
   Token bleibt als Variable im Prozess für erneutes Laden; wird nicht in der
   Embedding-Datei oder Ergebnis-JSON gespeichert. Zum Entfernen `del HF_TOKEN`.
7. Prompt in Phase A einstellen und Phase A ausführen. Warten, bis die Meldung
   „Textencoder freigegeben“ und der Speicherbericht erscheinen.
8. Phase B ausführen. Bei Abbruch nicht unverändert erneut starten. Letzte Phase,
   RAM-Anzeige und Jupyter-Protokoll prüfen. Kleinere Bildauflösung behebt keinen
   Absturz beim Laden der Gewichte.
9. Erst nach „bereit“ die Generierungszelle ausführen. Seed, Schritte und Guidance
   können für weitere Versuche geändert werden. Promptänderungen benötigen erneut
   Phase A und B, weil die Textencoder absichtlich nicht behalten werden.
10. Ergebnis-ZIP herunterladen, bevor die Colab-VM beendet wird.

`flux_live_inputs/flux_prompt_embeddings.pt` enthält Embeddings, Modellkennung,
Tokenlänge und den Prompt im Klartext. Nach einem reinen Kernelneustart kann Phase B
die Datei wieder laden, sobald Einrichtung, Upload-/Arbeitsordner und Token wieder
verfügbar sind. Nur selbst erzeugte `.pt`-Dateien verwenden. Bei einer neuen VM
müssen Dateien erneut hochgeladen bzw. berechnet werden. Ein vorhandener
Downloadcache wird automatisch genutzt; fehlende Dateien werden nachgeladen.

## Ergebnisse und Reproduzierbarkeit

Die Generierungszelle speichert Bild, Vergleich und JSON mit Modell, Prompt, Seed,
Schritten, Guidance, Klassen, Auflösung, Quantisierung, Datentyp, Tokenlänge und
Ladestrategie. Ein fester Seed garantiert keine identischen Bilder über verschiedene
GPU-/Paketversionen hinweg. Englisch ist der Startprompt; deutsche Prompts sind
hier nicht auf Qualität geprüft.

Installation: Diffusers 0.39.0, Transformers 4.57.6; Accelerate und bitsandbytes
haben Versionsbereiche. Colabs CUDA-PyTorch wird nicht gezielt ersetzt.
Die Diagnose protokolliert tatsächlich installierte Versionen. Beim bisherigen
Versuch: PyTorch 2.11.0+cu130, Accelerate 1.15.0, bitsandbytes 0.50.2.
Dies ist kein vollständig eingefrorenes Environment.

## Validierungsgrenzen und Quellen

Lokale Syntax-/Strukturprüfung und modellfreie Schnittstellentests ersetzen keinen
echten GPU-Test. Der neue Ablauf und die Bildqualität sind auf der Colab-T4 noch
nicht durch einen vollständigen Lauf bestätigt. Die endgültige Absturzursache ist
weiterhin offen. Vorquantisierte Modelle, andere Quantisierungsbackends und kleinere
Inpainting-Modelle wurden mit dieser Änderung nicht eingeführt oder verglichen.

Lokal geprüft: alle Python-Zellen syntaktisch gültig und Zell-IDs eindeutig;
die fünf vorhandenen Inpainting-Tests bestehen. Ein zusätzlicher simulierter
Durchlauf beider Ladephasen prüfte das Speichern/Laden der Embeddings, die Freigabe
des T5-Objekts vor dem Transformer-Laden sowie wiederholtes Ausführen beider Phasen.
Dabei wurden keine Modellgewichte geladen und keine CUDA-Operationen ausgeführt;
Paketkompatibilität und tatsächlicher Spitzenbedarf sind damit nicht validiert.

- [FLUX-Varianten und Fill-Pipeline](https://huggingface.co/docs/diffusers/api/pipelines/flux)
- [Quellcode der verwendeten Fill-Pipeline, v0.39.0](https://github.com/huggingface/diffusers/blob/v0.39.0/src/diffusers/pipelines/flux/pipeline_flux_fill.py)
- [Bitsandbytes-Quantisierung](https://huggingface.co/docs/diffusers/quantization/bitsandbytes)
- [Speicheroptimierungen](https://huggingface.co/docs/diffusers/optimization/memory)
- [Modellkarte und Lizenz](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev)
