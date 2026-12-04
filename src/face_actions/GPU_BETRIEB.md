# GPU-Betriebsweg: getrennte Qwen- und SDXL-Dienste

Entscheidung vom 1. Dezember 2026 für den Prototypen bis Sonntag, 6. Dezember:

**Lokaler Browser und Bildzustand auf CPU, Qwen und SDXL als zwei unabhängige
GPU-Dienste. Keine gemeinsame Belegung einer einzelnen 16-GB-GPU mit beiden
geladenen Modellen.** Die Aufträge bleiben lokal nachvollziehbar und beide
Werkzeuge sind unabhängig testbar. Der neue Branch baut keinen bezahlten
Modell-API-Zugang ein.

| Bestandteil | Betriebsweg | Übertragene Daten |
|---|---|---|
| Browser, Validator, Adapter, Warping, Farbe, Maskenprüfung | lokal, `python -m src.appearance`; bestehende Warping-App getrennt | lokal |
| Qwen3-14B | eigener Textdienst, Port 8789, `face_actions_qwen.ipynb` | nur Text und JSON |
| SDXL-Inpainting | eigener GPU-Dienst, Port 8788, `appearance_gpu_service.ipynb` | Arbeitsbild, Maske und Bildbeschreibung |

Ein geeigneter GPU-Host kann später beide Dienste bereitstellen, sofern sein
Speicher im echten gemeinsamen Lasttest ausreicht. Das wird hier nicht
vorausgesetzt und ist kein Ziel dieses Vorbereitungsschritts.

## Wenn nur eine GPU verfügbar ist

Die getrennten Prüfungen nacheinander durchführen: erst den Qwen-Sprachvergleich
und JSON-Export, dann Qwen beenden und SDXL für dieselben gespeicherten Aufträge
nutzen. Die JSONs lassen sich lokal ohne Qwen in den vierten Browserbereich
einfügen. Manuelles ZIP-Schieben von Bildern ist dafür nicht nötig, wenn der
SDXL-Browserdienst verbunden ist.

Für eine durchgehend verbundene Oberfläche mit beiden Modellen braucht dieser
Betriebsweg zwei gleichzeitig verfügbare, erlaubte GPU-Worker oder einen dafür
getesteten größeren Host. Er beansprucht nicht, dass kostenlose Colab-Ressourcen
das dauerhaft bereitstellen. Ressourcenverfügbarkeit und Nutzungsgrenzen gelten;
der [Colab-FAQ](https://research.google.com/colaboratory/faq.html) entsprechend
ist eine geeignete Laufzeit für primäre Browsernutzung nötig. Die reinen
Notebook-Sprachtests benötigen keinen externen Dienst und keinen Tunnel.

## Speicherbedarf: Schätzung und Messung auseinanderhalten

Das [Qwen3-14B-Modell](https://huggingface.co/Qwen/Qwen3-14B) besitzt rund
14,8 Milliarden Parameter. Nur die theoretischen 4-Bit-Werte entsprächen etwa
7,4 GB bzw. 6,9 GiB. Das ist **keine Gesamtspeicherangabe**: Nicht quantisierte
Teile, Quantisierungsdaten, KV-Cache, Aktivierungen und Laufzeit kommen hinzu.
[Bitsandbytes](https://huggingface.co/docs/transformers/quantization/bitsandbytes)
reduziert den Bedarf, beseitigt diese zusätzlichen Speicheranteile aber nicht.

Die vorhandene Qwen-Ladeprüfung verlangt mindestens 14 GiB Gerätespeicher und
12 GiB frei; 16-GB-Klasse bleibt das Testziel. Das neue Kontextlimit beträgt
8192 Token einschließlich bis zu 384 Ausgabetoken. Alte Warping-Payloads behalten
ihre bisherigen Limits. Der tatsächlich verwendete Prompt ist kürzer; das Limit
ist kein Versprechen, dass jeder maximal lange Kontext auf jeder T4 passt.
Der ursprüngliche Checkpoint-Download braucht weiter ungefähr 30 GB;
die Ladeprüfung plant 35 GiB freien Cache ein, falls noch nicht vollständig geladen.

SDXL nutzt FP16, CPU-Offloading und VAE-Tiling. 1024 Pixel sind die Zielauflösung,
768 oder 512 können manuell als Vergleich bzw. bei Speicherknappheit gewählt
werden. [Diffusers dokumentiert](https://huggingface.co/docs/diffusers/optimization/memory)
den Speicher-/Geschwindigkeitskompromiss des Offloadings. Es gibt keinen
automatischen Wechsel, der einen Vergleich unbemerkt verändert.

## Vorbereitetes Messprotokoll

Qwen speichert im Notebook-Bericht:

- Modell-ID, feste Revision, Quantisierung und Paketversionen;
- `model_memory_bytes` aus `get_memory_footprint()`;
- freie/gesamte, zugewiesene und reservierte CUDA-Bytes nach dem Laden;
- pro Inferenz Speicher davor und danach sowie maximale Zuweisung/Reservierung;
- Prompt-/Ausgabetoken und tatsächliche Laufzeit.

SDXL speichert im Ergebnisauftrag `gpu_memory` mit Gerätegröße, freiem Speicher
vorher/nachher und maximaler Zuweisung/Reservierung während des Laufs. Das gilt
für den eigentlichen GPU-Prozess; CPU-Offload-Speicher ist damit nicht vollständig
gemessen. CUDA-Allocatorwerte sind außerdem nicht identisch mit dem gesamten
vom Treiber belegten Gerätespeicher.

Bei CUDA-OOM beendet der Qwen-Prüflauf die Serie und erhält den Teilbericht;
es gibt keinen automatischen Neustart oder Wechsel zu einem anderen Modell.

**Stand dieser Umsetzung:** Lokal ist keine CUDA-GPU verfügbar. Auf ausdrücklichen
Wunsch wurde kein echter GPU-Test ausgeführt. Es liegen daher noch keine neuen
Qwen- oder SDXL-Spitzenwerte vor. Der Betriebsweg ist festgelegt, die Messung
ist vorbereitet und bleibt vor einer Aussage über Echtzeit oder gemeinsamen
Betrieb erforderlich.
