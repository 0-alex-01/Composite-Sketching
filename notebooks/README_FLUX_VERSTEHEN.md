# FLUX verstehen: vom Download bis zum fertigen Bild

Dieser Guide erklärt den Ablauf in [flux_live_colab.ipynb](flux_live_colab.ipynb)
und warum ein späterer Versuch wesentlich schneller sein kann als der erste.
Die technischen Entscheidungen und Diagnosen stehen in der
[Notebook-README](README.md). Stand: 2. November 2026.

## 1. Das mentale Bild: Werkzeug holen, aufbauen, benutzen

Stell dir FLUX als eine große Maschine mit mehreren Werkzeugen vor:

1. **Installieren:** Die Software bereitstellen, die die Maschine bedienen kann.
2. **Herunterladen:** Die bereits trainierten Modellteile auf die Festplatte holen.
3. **Laden:** Die benötigten Modellteile in den Arbeitsspeicher beziehungsweise
   Grafikspeicher bringen und im aktuellen Ablauf teilweise quantisieren.
4. **Prompt verarbeiten:** Den Text in Zahlen übersetzen, die FLUX versteht.
5. **Bild erzeugen:** Mit Bild, Maske und Textrepräsentation die Bearbeitung berechnen.
6. **Speichern:** Ergebnisbild, Vergleich und Einstellungen als Dateien ablegen.

**Heruntergeladen ist nicht dasselbe wie geladen.** Ein Modell kann bereits auf
der Festplatte liegen und trotzdem erst mehrere Minuten Vorbereitung benötigen.
Es wird dabei nicht neu trainiert. Wir verwenden ein vortrainiertes Modell;
seine Gewichte sind die beim früheren Training erlernten Zahlenwerte.

## 2. Was wird eigentlich heruntergeladen?

| Bestandteil | Bedeutung im Projekt | Wann wird er gebraucht? |
| --- | --- | --- |
| Python-Pakete wie Diffusers, Transformers und bitsandbytes | Programmcode zum Laden und Ausführen des Modells und zur Quantisierung | Bei der Einrichtung der Python-Umgebung |
| FLUX-Transformer | Der große Modellteil, der die Bildbearbeitung schrittweise berechnet | Bei der Bildgenerierung, Phase B |
| T5 und CLIP | Textencoder: übersetzen den Prompt in Zahlenrepräsentationen | Bei der Prompt-Verarbeitung, Phase A |
| Tokenizer und Konfigurationsdateien | Regeln zum Zerlegen des Texts sowie Beschreibung des Modellaufbaus | Beim Aufbau der passenden Modellteile |
| VAE | Übersetzt zwischen Bildpixeln und der kompakteren internen Bilddarstellung | Beim Verarbeiten und Ausgeben des Bildes |

Die Modellteile gehören zu `black-forest-labs/FLUX.1-Fill-dev` auf Hugging Face.
Große Gewichte sind auf mehrere Dateien verteilt. Deshalb erscheinen beim Laden
oft mehrere **Checkpoint-Shards**: Das sind Teile desselben Modells, keine
verschiedenen Modelle und keine neu erzeugten Bilder.

Das Notebook lädt bei Bedarf die Bestandteile seiner jeweiligen Phase.
Ein bereits vorhandener FLUX-Ordner beweist deshalb noch nicht, dass alle für
Phase A und Phase B benötigten Dateien vollständig heruntergeladen wurden.

Das selbst hochgeladene `flux_colab_inputs.zip` ist etwas anderes: Es enthält
unseren Utility-Code, das Eingabebild und die Maske, **keine FLUX-Modellgewichte**.
Der Hugging-Face-Token dient dem Zugriff auf das Modell; er ist kein Modellteil.

## 3. Muss ich alles jedes Mal neu herunterladen?

**Normalerweise nur einmal pro erhaltenem Cache und benötigter Modellversion.**
Die Hugging-Face-Bibliotheken legen Downloads im Notebook standardmäßig unter
`~/.cache/huggingface/hub` auf der Festplatte des Colab-Servers ab. Bereits
vorhandene passende Dateien werden wiederverwendet; fehlende Dateien werden
nachgeladen. Dabei können weiterhin Zugriffs- und Versionsprüfungen stattfinden.

| Situation | Was ist erneut nötig? |
| --- | --- |
| Noch ein Bild, gleiche laufende Pipeline | Kein erneuter Modelldownload und kein erneutes Laden der Pipeline |
| Phase A oder B erneut ausführen, Cache vollständig vorhanden | Modellteile erneut laden und gegebenenfalls quantisieren; Gewichte normalerweise nicht erneut herunterladen |
| Nur Python-Kernel neu starten, dieselbe Colab-VM bleibt erhalten | Variablen und geladene Modelle wiederherstellen; vorhandene Dateien und Downloads können weiterverwendet werden |
| Neue Colab-VM oder gelöschte Laufzeit | Pakete, Eingabedateien und Modellcache gegebenenfalls erneut bereitstellen; der bisherige lokale VM-Speicher ist nicht verlässlich verfügbar |
| Cache gelöscht, benötigte Dateien fehlen oder andere Modellversion | Entsprechende Dateien erneut herunterladen |

Ein erneutes Verbinden im Browser oder in VS Code bedeutet nicht automatisch,
dass eine neue VM gestartet wurde. Entscheidend ist, ob derselbe Server samt
Dateien und gegebenenfalls Python-Prozess noch lebt.

**Der aktuelle Ablauf richtet keinen dauerhaften Cache auf Google Drive ein.**
Downloads auf dem Colab-Server sind daher nicht automatisch dauerhaft gesichert.
Auch ein Download auf deinen Laptop steht dem entfernten Colab-Server nicht
automatisch zur Verfügung.

Die 4-Bit-Quantisierung passiert hier beim Laden der ursprünglichen Gewichte.
Das Notebook speichert keinen eigenen dauerhaft quantisierten Modellcheckpoint.
Deshalb heißt „4 Bit im GPU-Speicher“ weder „nur ein Viertel herunterladen“ noch
„beim nächsten Start entfällt die Quantisierung“.

## 4. Festplatte, RAM und VRAM auseinanderhalten

| Ort | Was liegt dort? | Was bleibt nach einem reinen Kernelneustart? |
| --- | --- | --- |
| Festplatte der Colab-VM | Downloadcache, hochgeladene Dateien, gespeicherte Embeddings und Ergebnisse | Normalerweise erhalten, solange die VM und ihre Dateien erhalten bleiben |
| CPU-RAM des Colab-Servers | Python-Variablen, Zwischenwerte und zeitweise Modell-Ladedaten | Die Daten des bisherigen Python-Prozesses gehen verloren |
| GPU-VRAM | Geladene Modellteile und Tensoren für die GPU-Berechnung | Die vom beendeten Prozess gehaltenen Daten müssen neu geladen werden |

Der Laptop zeigt das Notebook an und überträgt Eingaben. Bei verbundenem
Colab-Kernel rechnet der entfernte Server. Die 8 GB RAM des Laptops sind deshalb
nicht die RAM-Grenze dieses Modellprozesses.

`torch.cuda.empty_cache()` gibt ungenutzte Speicherblöcke des PyTorch-GPU-Caches
frei. Es löscht nicht den Hugging-Face-Downloadcache und entfernt auch kein noch
benutztes Modell. Dafür müssen zuerst dessen Referenzen freigegeben werden.

## 5. Was machen Phase A und Phase B?

### Phase A: den Text vorbereiten

T5 und CLIP verarbeiten den Prompt. Das Ergebnis sind **Prompt-Embeddings**:
Zahlentensoren, die den Text für die Bildpipeline repräsentieren.
Das Notebook speichert sie zusammen mit Prompt, Modellkennung und Tokenlänge
unter `flux_live_inputs/flux_prompt_embeddings.pt`.

Anschließend werden die Textencoder freigegeben. Ihre Gewichte bleiben im
Downloadcache auf der Festplatte, belegen aber nicht mehr als geladene
Textencoder den knappen Speicher während der Bildgenerierung.

### Phase B: die Bildmaschine bereitstellen

Jetzt werden der quantisierte FLUX-Transformer und der VAE geladen. Die
Textencoder werden dabei ausgelassen; ihre vorbereiteten Embeddings reichen aus.
Transformer und VAE bleiben während der Bildberechnung auf der GPU.

Das spart die gleichzeitige Speicherbelegung durch Text- und Bildmodelle und
vermeidet CPU-Offloading im Generierungslauf. Auch das Laden auf die GPU benötigt
weiterhin CPU-RAM; die Strategie beseitigt nicht jede mögliche Speichergrenze.

Nach einem reinen Kernelneustart kann Phase B die gespeicherten Embeddings wieder
einlesen, sofern die Datei erhalten blieb und Einrichtung, Arbeitsordner sowie
Token wieder verfügbar sind. Phase A muss für denselben vorbereiteten Prompt
dann nicht erneut rechnen. Die Datei enthält auch den Prompt im Klartext.

## 6. Warum konnte es von ungefähr 30 auf 5 Minuten sinken?

Mehrere Effekte können zusammenkommen. Ohne vergleichbare Zeitmessungen des alten
Versuchs lässt sich der Faktor sechs nicht eindeutig auf einzelne Änderungen
aufteilen. Der aktuelle Code zeigt aber diese konkreten Unterschiede:

| Maßnahme | Warum kann sie helfen? | Grenze der Aussage |
| --- | --- | --- |
| 20 Generierungsschritte im Notebook statt 50 im lokalen Standardaufruf | Weniger Wiederholungen der aufwendigen Bildberechnung | Bei sonst gleichen Bedingungen benötigt der iterative Teil grob 40 % der Zeit; für den früheren Lauf sind 50 Schritte nicht belegt |
| Kein CPU-Offloading während der Bildgenerierung | Vermeidet wiederholte Transfers von Modellteilen zwischen CPU-RAM und GPU | Wie groß der frühere Transferaufwand war, ist nicht gemessen |
| NF4-Quantisierung von T5 und Transformer | Weniger Speicher für die Gewichte; ermöglicht den GPU-Ablauf bei knappem VRAM | 4 Bit bedeutet nicht automatisch vierfache Geschwindigkeit |
| Arbeitsgröße maximal ungefähr 512 Pixel pro Seite | Begrenzt Bildtokens, Rechenarbeit und Aktivierungen | Der Zeitgewinn hängt von der früheren Auflösung ab; das Raster wird auf Vielfache von 16 gerundet |
| Vorhandener Downloadcache | Gewichte müssen nicht erneut über das Netzwerk übertragen werden | Hilft nur für bereits vollständig vorhandene Dateien |
| Geladene Pipeline und vorbereitete Embeddings wiederverwenden | Weitere Bilder überspringen erneute Vorbereitung | Gilt nur, solange die passenden Zustände verfügbar sind |

Auf der beobachteten T4 verwendet das Notebook FP16 als Rechentyp; BF16 wird nur
auf geeigneter Hardware gewählt. Das ist eine weitere Anpassung an die GPU,
aber kein hier separat gemessener Beschleunigungsfaktor.

**Es bleibt FLUX.1-Fill-dev.** Die kürzere Laufzeit beruht nicht auf einem
nachgewiesenen Wechsel zu FLUX schnell. Weniger Schritte, Quantisierung und eine
eventuell kleinere Auflösung können das Ergebnis verändern; gleiche Qualität
wurde im Projekt nicht durch einen Vergleich nachgewiesen.

## 7. Was muss ich für den nächsten Versuch ausführen?

| Gewünschte Änderung | Nötiger Ablauf bei noch laufendem Kernel |
| --- | --- |
| Nur anderer Seed, andere Schrittzahl oder Guidance | Werte in der Generierungszelle ändern und diese erneut ausführen |
| Gleiches Bild und gleicher Prompt, ein weiteres Ergebnis | Nur Generierungszelle erneut ausführen; gleicher Seed und gleiche Einstellungen können wieder dasselbe Ergebnis liefern |
| Anderes Bild, andere Maske oder andere Arbeitsgröße | Eingaben gegebenenfalls neu hochladen/entpacken, Masken- und Arbeitsbildzelle erneut ausführen, danach generieren; bei gleichem Prompt kann die Pipeline bleiben |
| Anderer Prompt | Phase A mit neuem Prompt, danach Phase B und Generierung ausführen |
| Neue Colab-VM | Einrichtung und benötigte Dateien wiederherstellen; anschließend den Ablauf erneut durchlaufen |

Nur `PROMPT` zu ändern erzeugt keine neuen Embeddings. Das Notebook prüft diesen
Fall vor der Generierung. Phase A entfernt außerdem eine eventuell vorhandene
Bildpipeline, um Speicher für die Textencoder zu schaffen; danach ist deshalb
Phase B erneut nötig.

## 8. Welche Zeit messe ich eigentlich?

Eine komplette Sitzung enthält unterschiedliche Zeitanteile:

**Installation + Download + Laden/Quantisieren + Prompt-Verarbeitung +
Bildgenerierung + Ausgabe/Speichern.**

Die Meldung `Dauer: ... s` in der Generierungszelle startet erst, nachdem Phase A
und Phase B abgeschlossen sind. Sie umfasst dort den Pipeline-Aufruf, das
Zusammensetzen mit dem Original sowie Speichern und Anzeigen der Ergebnisse.
Sie misst nicht den Modelldownload oder das vorherige Laden.

Im gespeicherten Notebook-Output steht einmal `Dauer: 34.5 s`. Das ist eine
Einzelbeobachtung dieses Zellabschnitts, keine Zusage für künftige Durchläufe und
keine Messung der gesamten Sitzung. Ein Vergleich von „30 Minuten beim ersten
Start“ mit „5 Minuten beim nächsten Versuch“ kann also unterschiedliche Arbeiten
enthalten. Für einen fairen Vergleich dieselbe GPU, Auflösung und Schrittzahl
verwenden und Vorbereitung sowie Generierung getrennt messen.

Ergebnisse liegen auf der VM unter `flux_live_results`. Vor dem Beenden der
Colab-VM das Ergebnis-ZIP herunterladen, damit Bilder, Vergleich und
Einstellungsdateien erhalten bleiben.
