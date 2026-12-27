# Bildbearbeitung ohne LLM: direkt oder per Testpaket

Zusätzlich: [`face_actions_qwen.ipynb`](face_actions_qwen.ipynb) prüft 20 feste
Textfälle für Warping, Farbe und Bart auf einer getrennten Qwen-GPU. Es verändert
keine Bilder und startet standardmäßig keinen Tunnel. Der neue Browserbereich
kann denselben Auftrag auch als JSON **ohne Qwen** prüfen und anwenden.
[Anleitung und offene GPU-Abnahme](../../src/face_actions/README.md).

Lokal starten:

```powershell
.venv/Scripts/python.exe -m src.appearance
```

Augen-, Haarfarbe und Hautton laufen lokal auf CPU. Die Iris verwendet die
vorhandene MediaPipe-Installation; Haut und Haare werden bei Bedarf mit FaRL
segmentiert. Masken können gezeichnet, radiert und als PNG importiert werden.

Für direkte Bart-/Frisurtests
[`appearance_gpu_service.ipynb`](appearance_gpu_service.ipynb) in einer geeigneten
GPU-Laufzeit ausführen. Dienst-Adresse und Verbindungscode lokal im Inpainting-
Panel eintragen. **Bearbeitung starten** überträgt Bild und Maske automatisch;
Ergebnis und Differenz erscheinen ohne manuellen ZIP-Austausch.
Das Modell bleibt geladen; kein Qwen und kein kostenpflichtiger Modell-API-Key.
Colab-Betriebsgrenzen und Cloudflare-Übertragung beachten:
[vollständige Anleitung](../../src/appearance/DIRECT_GPU.md).

Alternativ für Bartentfernung und Frisuren in der Oberfläche ein Testpaket exportieren,
[`appearance_inpainting.ipynb`](appearance_inpainting.ipynb) in einer separaten
Colab-GPU-Laufzeit ausführen und das Ergebnis-ZIP wieder lokal importieren.
Kein Qwen, API-Key oder Tunnel. Das Notebook enthält den benötigten Code und
lädt SDXL erst beim ersten Bearbeitungslauf. Mehrere Testpakete verwenden
dieselbe geladene Pipeline. Bilddaten gelangen erst durch den manuellen Upload
nach Colab. Die echte GPU-Bildqualität ist noch manuell zu prüfen.

Details: [Farbe und Masken](../../src/appearance/README.md),
[Bart-/Frisurtests und Prüfgrenzen](../../src/appearance/INPAINTING.md).

Notebook nach Codeänderungen neu erzeugen:

```powershell
.venv/Scripts/python.exe -m src.appearance.prepare_colab
.venv/Scripts/python.exe -m src.appearance.prepare_gpu_colab
```
