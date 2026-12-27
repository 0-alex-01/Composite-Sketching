# Prüfung der ersten Bildmodell-Läufe vom 18.12.2026

Die drei ZIPs unter `evaluation/model_stuff/` wurden ohne Ausführung enthaltenen Codes geprüft. Warping erzeugte sechs Bilder; SDXL erzeugte neun Bilder mit deutlichen Artefakten. MaskGAN lieferte keine Modellantwort: Der konfigurierte Checkpoint war nicht vorhanden. Ein Qualitätsvergleich von MaskGAN ist daraus nicht möglich.

## Gemeinsame Bedingungen und Status

Alle drei Läufe verwenden dieselben eingefrorenen Eingaben und Prompts: `methods-three-prompts-v1`, Bilder 05026, 05563 und 05960, 512×512, Seed 42. Experiment-SHA: `22eb197b15fecdc5ff5143fab031fdc9b1c67e0c0979e24b23dae7e8f3eaac02`; Quellpaket-SHA: `8745cb9f547061fb046b0c0be67e9f2d06c0a8979b8ef4d15e6010b17e060553`.

| Archiv | Ausgeführt | Nicht unterstützt | Technischer Status |
| --- | ---: | ---: | --- |
| warp-20261218T105630826848Z.zip | 6 | 3 Bartzellen | abgeschlossen |
| sdxl-20261218T110829186015Z.zip | 9 | 0 | abgeschlossen; visuelle Fehler |
| maskgan-20261218T112159273915Z.zip | 0 | 6 Bartzellen | Modellladen vor allen 12 unterstützten Ergebniszellen gescheitert |

GPU: Tesla T4, Torch 2.11.0+cu128. SDXL: Diffusers 0.39.0, Transformers 4.57.6, Accelerate 1.15.0. SDXL-Checkpoint `diffusers/stable-diffusion-xl-1.0-inpainting-0.1`, Revision `115134f363124c53c7d878647567d04daf26e41e`, FP16, GPU-resident.

## SDXL: anderer Aufbau als im Prototyp

Die gespeicherten `request.json` und Diagnosen zeigen bei allen neun Fällen `inference_size=[512,512]`, `inference_crop=[0,0,512,512]`, `region='custom'`, `operation='custom'`. Schritte 25, Guidance 7,5 und Stärke 0,99 entsprechen bereits dem Prototyp-Bartprofil; diese Werte erklären die Abweichung daher nicht allein.

| Vorbereitung | Erster Vergleichslauf | Prototyp für Bart / korrigierter Vergleich |
| --- | --- | --- |
| Bartoperation | `custom` | `add_beard`, Region `beard` |
| Modelleingang | ganzes Bild, 512×512 | Gesichtsausschnitt, bis 1024 Pixel |
| Maskenabschluss | direkte Geometrie-Maske | gemeinsamer weicher innerer Rand, 2 Pixel wie im Prototyp |
| Negativprompt | enthält `changed facial features` | Prototyp-Bartprofil ohne dieses pauschale Verbot |
| Endgröße | 512×512 | weiterhin 512×512 |

Das Modell ist laut [offizieller Modellkarte](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) bei 1024×1024 für Inpainting trainiert. Der Vergleichsadapter hatte die vorhandene lokale Vorbereitung umgangen. Bei Nase/Lippen wird in der korrigierten Fassung das ganze gemeinsame Original intern auf 1024 vergrößert; der Prototyp selbst verwendet für diese Formwünsche Warping und bietet daher keinen entsprechenden regulären SDXL-Geometrieauftrag.

Sichtprüfung aller neun SDXL-Ergebnisse: verfärbte Nasenregionen, bei Lippen teilweise kosmetische Färbung statt kontrollierter Vergrößerung und sichtbare polygonale Übergänge an den Bartflächen. Beim Bild 05563 ist kein überzeugender Vollbart erkennbar. Warping zeigt dagegen lokale Formänderungen ohne diese generierten Haut-/Farbflächen. Dies ist eine qualitative Prüfung von drei Bildern mit einem Seed, keine verblindete Qualitätsmessung.

Außerhalb der freigegebenen Maske ist die Pixelabweichung bei allen neun SDXL-Ergebnissen exakt null. Damit liegt kein Versatz beim Rückeinsetzen des Gesamtbilds vor; die Artefakte befinden sich in den generierten/überblendeten Bereichen. Die protokollierten GPU-Spitzen liegen bei etwa 7,17 GiB; kein CUDA-Abbruch. Das belegt keine allgemeine Speicheranforderung für die neue 1024-Pixel-Fassung.

## MaskGAN: Gewichte fehlen

`run.json` und Traceback nennen genau:

```text
MaskGAN-Checkpoint fehlt: /content/drive/MyDrive/Composite-Sketching/weights/latest_net_G.pth
```

Es gab weder Generator-Inferenz noch Segmentierungsfehler oder GPU-Speicherabbruch. Die lokal vorhandene Datei liegt unter `data/maskgan/checkpoints/label2face_512p/latest_net_G.pth` (358.896.059 Bytes), das originale Archiv unter `data/maskgan/checkpoints/maskgan_checkpoints.zip`. Ein vorhandener Laptop-Pfad ist noch kein vorhandener Colab-/Drive-Pfad. Der neue Notebook-Vorlauf prüft typische Pfade und bietet bei Bedarf den Upload genau dieser vorhandenen Datei an.

## Neue Ausführung

Die unveränderten drei deutschen Wünsche und englischen Modellprompts bleiben erhalten. `methods-three-prompts-v2` friert neue gemeinsame Masken und die korrigierte SDXL-Vorbereitung ein. Alle Einzelnotebooks aus derselben aktualisierten Fassung und denselben neuen Versuchsordner verwenden; Warping ebenfalls kurz neu ausführen. Alte Ergebnisse bleiben unter Version 1 erhalten. Der Sammler lehnt eine Mischung unterschiedlicher Quellpakete weiterhin ab.

Version 2 verändert mehrere Vorbereitungsbedingungen gemeinsam. Eine Verbesserung ließe sich daher nicht isoliert einem einzelnen Parameter zuschreiben. Weder wurden neue SDXL-GPU-Bilder erzeugt, noch wird eine bessere Qualität vorweggenommen. Präzise Nasen-/Lippengeometrie ist auch mit korrekter Vorbereitung keine garantierte Stärke dieses Inpainting-Modells.

## Archiv-Prüfsummen

Die ZIP-Integrität, alle gemeinsamen Datei-Hashes und alle gespeicherten Ergebnis-Hashes wurden geprüft. Der Pixelschutz außerhalb der SDXL-Maske wurde zusätzlich direkt an allen neun Ergebnisbildern nachgerechnet.

| Archiv | SHA-256 |
| --- | --- |
| maskgan-20261218T112159273915Z.zip | `b3505708617edda3c6f4836e12283b710ff34c939d210d172cbdaf24189e5f4f` |
| sdxl-20261218T110829186015Z.zip | `c02740cea0933799f872e9f417833e110c265fec8dc957e823f7a1590763b745` |
| warp-20261218T105630826848Z.zip | `689472f77475adfceef4b62bbed7ff8de4856bb40492b85879dde9bfd72a3cd6` |
