# Manuelle Bildbearbeitung ohne LLM

Lokal starten:

```powershell
.venv/Scripts/python.exe -m src.appearance
```

Augen-, Haarfarbe und Hautton laufen lokal auf CPU. Die Iris verwendet die
vorhandene MediaPipe-Installation; Haut und Haare werden bei Bedarf mit FaRL
segmentiert. Masken können gezeichnet, radiert und als PNG importiert werden.

Für Bartentfernung und Frisuren in der Oberfläche ein Testpaket exportieren,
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
```
