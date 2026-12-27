# Bildmodellvergleich und Einordnung des finalen Prototypen

Stand: 18.12.2026. Grundlage sind die fünf vollständigen Modellläufe und das gemeinsame Vergleichs-ZIP unter `evaluation/model_stuff/`. Die Ergebnisse stützen die Aufteilung in geometrische Werkzeuge und generative Ergänzungen. Sie zeigen zugleich, dass SDXL bei diesen Vollbartwünschen nicht die beste sichtbare Zielerfüllung liefert: Hier ist FLUX Kontext der stärkste Kandidat, allerdings mit erheblich längerer gemessener Laufzeit.

## Geprüfte Grundlage

- Drei Originalbilder: 05026, 05563 und 05960; drei Wünsche: Nase mittel breiter, beide Lippen mittel voller, natürlicher Vollbart.
- `methods-three-prompts-v2`, gemeinsame Originale und Ausgaben 512×512, Seed 42, gemeinsame Masken mit 2 Pixel weichem innerem Rand.
- Alle fünf Läufe haben dieselbe Quellpaket-SHA `224fcffab458be4cd229285b3391d788f35f59d6fa38f16f5a5609b8c1301f1c` und Experiment-SHA `204cc749c656b7f39b5e99061e4690d31252658da367acef2343b5cad4228821`.
- 45 tatsächlich erzeugte Ergebnisbilder und neun N/A-Zellen. Keine fehlgeschlagenen unterstützten Aufgaben. MaskGAN ist diesmal vollständig gelaufen.
- ZIP-Integrität, Eingabe- und Ergebnisprüfsummen, Übereinstimmung des Tabellenexports mit den Modellläufen und die Pixelmaße wurden unabhängig nachgerechnet.
- Die Bildbeurteilung ist eine explorative Sichtprüfung durch Codex, keine verblindete menschliche Bewertung, keine Identitätsmessung und keine automatisch berechnete Qualitätsquote.

Quellarchive, Revisionen, Quantisierung und Paketstände: [analysis.json](analysis.json). Nachrechnung ohne neue Modellrequests: [reproduce.py](reproduce.py).

Die großen Quell-ZIPs werden lokal aufbewahrt und gehören nicht zum Repository.
Für eine erneute Nachrechnung müssen die in `analysis.json` genannten Archive
unter `evaluation/model_stuff/` bereitgestellt werden. Tabellen, Protokolle und
die separate [T4-Präzisionsdiagnose](t4-precision-report.json) sind hier enthalten.

## Sichtbarer Vergleich

| Ansatz | Nase / Lippen | Vollbart M03 | Bedeutung für den Prototyp |
| --- | --- | --- | --- |
| Lokales Warping | Vorhandene Form wird verändert, ohne neue Haut, Lippenfarbe oder Zähne zu erfinden. Die Änderungen sind teilweise dezent, bleiben aber am gewünschten Merkmal. | In der Anbindung nicht unterstützt. | Passender Standard für begrenzte geometrische Änderungen. |
| MaskGAN global | Verändert zusätzlich Haare, Haut, Augen, Hintergrund und Kleidung; deutliche Rekonstruktions- und Texturverluste. | In der Anbindung nicht unterstützt. | Für das Ziel einer kleinen Änderung bei erhaltenem Ausgangsbild wenig geeignet. |
| MaskGAN lokal | Compositing erhält das übrige Bild. Die erzeugte Region kann glatter, anders gefärbt oder sichtbar angesetzt wirken; bei Lippen durchaus erkennbare Formänderung. | In der Anbindung nicht unterstützt. | Deutlich geeigneter als global, aber weiterhin Neusynthese der lokalen Region. Kein klarer Grund, das vorhandene Warping dafür zu ersetzen. |
| SDXL | Nasenänderungen teils sichtbar, aber auch Glättung und Licht-/Texturwechsel. Lippen werden teilweise zu geschminkten Lippen oder zu einem anderen Mund-/Zahnbild. | 05026 vor allem Schnurr-/Kinnbart, 05563 kein überzeugender Bart, 05960 Bart entlang Kinn/Kiefer. Der gewünschte Vollbart ist nicht durchgehend erreicht. | Vergleichsweise kurze Laufzeit und lokale Begrenzung, aber Bedarf an Maskenprüfung, Varianten und Ablehnen schlechter Kandidaten. |
| FLUX Fill, NF4 | Teilweise plastische Nasenänderungen; auch neue Schattierung oder Textur. Bei Lippen werden Form, Farbe und teilweise Zähne verändert. | Bei 05026 eher dünne/vereinzelte Bartanteile; 05563 keine überzeugende Bartgeneration mit sichtbaren Flächenartefakten; 05960 deutlicher Kinn-/Kieferbart. | In diesen Fällen kein durchgängiger Qualitätsgewinn gegenüber dem schnelleren SDXL. |
| FLUX Kontext, NF4 | Nase teilweise nur gering verändert; Lippen deutlich voller, teilweise mit zusätzlichem Schminkeffekt. Ganze Bilder werden neu bearbeitet. | Bei allen drei Bildern klar sichtbare, dichte und zusammenhängende Vollbärte. | Stärkste sichtbare M03-Zielerfüllung in diesem Lauf; ernstzunehmender Kandidat für einen optionalen Qualitätsmodus. Keine harte lokale Pixelgarantie. |

Detailansichten auf identischen Ausschnitten wurden im privaten lokalen
Arbeitscache unter `.cache/methods-comparison-20261218/` geprüft. Diese Bilder
gehören nicht zum Repository; der Originalexport ist
`evaluation/model_stuff/20261218T202234496850Z.zip`. Mit
[plot_three_examples.py](plot_three_examples.py) lässt sich aus diesem Export
eine gemeinsame Abbildung der drei Beispielaufgaben erzeugen.

Konkrete Gegenbeispiele sind für das Poster hilfreicher als eine pauschale Rangliste:

- **05026 / Lippen:** SDXL erzeugt stark rote, glänzende Lippen; gewünscht war eine Formänderung. FLUX Fill und Kontext verändern ebenfalls Lippenfarbe/-textur, aber unterschiedlich stark. Warping behält das vorhandene Erscheinungsbild wesentlich besser bei.
- **05563 / Bart:** SDXL und Fill setzen den gewünschten Vollbart nicht überzeugend um. Kontext liefert einen klaren dichten Vollbart. Dieses Beispiel spricht gegen eine pauschale Aussage, SDXL sei das beste Bartmodell.
- **05960 / Lippen:** SDXL und Fill verändern sichtbar Mundöffnung/Zähne. Damit ist eine stärkere Bildänderung nicht automatisch eine bessere Erfüllung von „Lippen voller“.
- **Alle drei / MaskGAN global:** Veränderungen außerhalb des gewünschten Merkmals sind deutlich sichtbar. Die lokale Variante zeigt, dass Compositing diese Nebenänderungen weitgehend unterdrückt; die Qualität des generierten Ausschnitts verbessert es dadurch nicht automatisch.

## Gemessene Zeiten

Alle Läufe protokollieren eine Tesla T4. Zeiten sind Sekunden pro ausgeführtem Bildauftrag, einschließlich aufgabenspezifischer Vorbereitung und Ergebnissicherung, ohne vorgelagertes Laden des Hauptmodells. Sie messen weder einen vollständigen Dialog noch gleichzeitig aktive Qwen-/Bildmodelle.

| Ansatz | Technisch ausgeführte Bilder | Median | Einordnung |
| --- | ---: | ---: | --- |
| Warping | 6 | 1,66 s | In dieser Messung am besten für unmittelbare Formkorrekturen geeignet. |
| MaskGAN global | 6 | 7,03 s | Enthält bei der ersten Aufgabe jedes Bildes die CPU-Segmentierung. |
| MaskGAN lokal | 6 | 0,26 s | Verwendet die bereits für die globalen Aufgaben berechneten Segmentierungen. |
| SDXL | 9 | 32,03 s | 25 Schritte, Guidance 7,5, FP16, Modelleingang 1024 Pixel. |
| FLUX Fill | 9 | 433,80 s = 7,23 min | 50 Schritte, Guidance 30, NF4/BF16, Modelleingang 512 Pixel. |
| FLUX Kontext | 9 | 894,47 s = 14,91 min | 50 Schritte, Guidance 2,5, NF4/BF16, Modelleingang 512 Pixel. |

**MaskGAN-Zeiten nicht als Beschleunigung durch lokales Compositing lesen:** Beide Varianten verwenden denselben Generator. Die ersten globalen Nasenfälle benötigen 40,31 / 13,79 / 13,80 Sekunden einschließlich Segmentierung. Die anschließenden globalen Lippenfälle benötigen 0,25–0,28 Sekunden. Lokale Aufgaben treffen auf warme Segmentierungscaches. Für einen isolierten Laufzeitvergleich müssten Vorbereitung und Generator getrennt gemessen oder beide Varianten mit gleich warmen Caches ausgeführt werden.

Das vorgelagerte Laden ist ebenfalls relevant: Warping 0,09 s, MaskGAN 5,34 s, SDXL 156,13 s, Fill 1005,95 s und Kontext 953,69 s. Das sind beobachtete Initialisierungszeiten dieser konkreten Sitzungen, keine reinen Downloadmessungen und keine allgemeingültigen Modellladezeiten. [Vollständige Zeitübersicht](runtime-summary.csv).

### FLUX auf T4: Rechenprofil vor allgemeiner Geschwindigkeitsaussage prüfen

Die Läufe melden ausdrücklich BF16 auf der T4. NVIDIA führt die T4 mit Compute Capability 7.5. Im verwendeten [PyTorch-2.11-Quellcode](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/cuda/__init__.py) prüft `is_bf16_supported()` standardmäßig einschließlich Emulation; native Unterstützung wird dort erst ab Major-Version 8 angenommen. Der Bildadapter verwendet diese Abfrage ohne `including_emulation=False`. Siehe auch [NVIDIAs GPU-Tabelle](https://developer.nvidia.com/cuda/gpus).

Daraus folgt: Der gespeicherte Lauf ist kein Nachweis nativer BF16-Beschleunigung auf der T4. Das ist eine plausible zusätzliche Laufzeitbremse, aber keine isoliert bewiesene Erklärung der langen Zeiten. Kernelprofile oder ein kontrollierter Alternativlauf fehlen. Die gemessenen 7/15 Minuten bleiben korrekt für diesen Lauf; daraus sollte keine allgemeine Aussage über die beste erreichbare FLUX-Geschwindigkeit oder andere GPUs abgeleitet werden. Die Inferenzkonfiguration und Originalresultate wurden für diese Auswertung nicht verändert.

## Was außerhalb der Maske passiert

Bei MaskGAN lokal, SDXL und Fill stimmen alle Pixel außerhalb der Vergleichsmaske exakt mit dem Original überein. Das wurde direkt an den Bildern nachgerechnet. Es ist eine Eigenschaft des Compositings, kein Beweis für richtig erzeugten Inhalt innerhalb der Maske.

MaskGAN global und Kontext bearbeiten das Gesamtbild. Bei Kontext sind die sichtbaren Gesamtänderungen hier wesentlich geringer als bei MaskGAN global, trotzdem besteht keine Garantie, Augen, Haare oder Hintergrund pixelgleich zu erhalten. Gerade neue Bartpixel unterhalb der alten Kinnkontur können außerhalb der engen Vergleichsmaske liegen und trotzdem zum Wunsch gehören. Eine Abweichung außerhalb dieser Maske ist daher nicht automatisch ein Qualitätsfehler.

Warping verwendet eigene geometrische Übergangs- und Schutzfelder. Seine kleinen Änderungen außerhalb der generischen Vergleichsmaske sind nicht unmittelbar mit einem Verstoß gegen den Pixelschutz gleichzusetzen. In allen sechs Läufen ist `motion_scale=1.0` protokolliert: keine zusätzliche Abschwächung des angeforderten Felds. Das bedeutet nicht, dass die sichtbare anatomische Breite unabhängig mit exakt 16 % Zuwachs gemessen worden wäre.

MAE und Anteil geänderter Pixel messen Veränderung, keine Zielerfüllung oder Identitätstreue. Eine fast unveränderte Nase kann wenig MAE und trotzdem einen unerfüllten Auftrag haben. [Direkt nachgerechnete Einzelwerte](verified-cases.csv).

## Verbindung zur Entwicklung des Prototypen

Die Bildversuche machen die vorhandene Werkzeugaufteilung nachvollziehbar:

1. **Startbild suchen und auswählen.** Retrieval bringt den Nutzer zu einem geeigneten Ausgangsbild. Diese Bildversuche bewerten nicht, ob HF-CLIP oder SigLIP2 dafür besser ist.
2. **Qwen übersetzt den Wunsch in einen begrenzten Werkzeugauftrag.** Validator und feste Adapter trennen Sprachinterpretation von Pixelbearbeitung. Diese Bildversuche verwenden bereits eingefrorene Aufträge und laden kein Qwen; sie sind kein End-to-End-Test des Dialogs.
3. **Warping verändert vorhandene Geometrie.** Die Ergebnisse bei Nase/Lippen passen zu dieser Entscheidung: schnelle, lokal kontrollierte Formänderung unter Wiederverwendung des vorhandenen Bildinhalts.
4. **Maskierte Farboperationen ändern vorhandene Farben.** Sie sind im Prototyp separat implementiert und wurden mit diesen drei Wünschen nicht eigens evaluiert.
5. **SDXL erzeugt neue Inhalte.** Ein neuer Bart kann durch reine Koordinatenverschiebung nicht entstehen. SDXL ist hier eine pragmatische Kombination aus vorhandener Integration, lokalen Masken und beobachteter Laufzeit; es wurde durch diesen Versuch nicht als visuell bestes Bartmodell bestätigt.
6. **Der Mensch prüft Maske, Varianten und Ergebnis.** Die generativen Fehlfälle zeigen den Nutzen von Vorschau, Bestätigung, mehreren Seeds und Undo. Diese Bedienhilfen begrenzen die Übernahme schlechter Ergebnisse; sie belegen keine bereits gemessene Verbesserung der Erfolgsquote.

Die separaten Qwen-Läufe erzielten 79/116 exakte Aufträge für 14B und 71/116 für 4B. Das unterstützt die Wahl des 14B-Profils im aktuellen Einstieg innerhalb dieses Projektvertrags; auch 14B bleibt fehlerbehaftet. Die Tests sind bekannte Regressions-/Entwicklungsfälle und erklären keine allgemeine Überlegenheit. Quelle: [gemeinsame Qwen-Nachrechnung](../qwen-comparison-20261217/REPORT.md).

Für die Architektur folgt daraus: Den geometrischen Kern beibehalten, den generativen Backend austauschbar halten und Kontext als Qualitätsalternative ernst nehmen. Eine Ablösung von SDXL müsste neben Zielerfüllung auch Bildtreue, tatsächliche Antwortzeit auf der Zielhardware, Masken-/Bestätigungsablauf und Speicherbedarf berücksichtigen. Aus erfolgreichen getrennten Modellläufen folgt kein Nachweis, dass alle Modelle gleichzeitig in den GPU-Speicher passen.

Diese Auswertung entstand nach der Implementierung wesentlicher Teile des Prototypen. Sie liefert nachträgliche Belege und Gegenbeispiele für die Entscheidungen; sie ist keine unabhängige Bestätigung sämtlicher Entwicklungsannahmen.

## Formulierung für das Poster

> In einem explorativen Vergleich auf drei Porträts wurden geometrische Änderungen mit lokalem Warping kontrolliert und mit geringer Laufzeit umgesetzt. Generative Verfahren erzeugten neue Bildinhalte, veränderten jedoch teilweise unerwünscht Textur, Farbe oder weitere Gesichtsmerkmale. FLUX Kontext zeigte bei den Vollbartwünschen die deutlichste Zielerfüllung, während SDXL im untersuchten Rechenprofil erheblich kürzere Bearbeitungszeiten erreichte. Die Ergebnisse begründen einen modularen Prototyp mit getrennten geometrischen und generativen Werkzeugen sowie menschlicher Ergebnisprüfung.

Auf dem Poster den Umfang sichtbar nennen: **3 Bilder × 3 Wünsche, Seed 42, explorative Sichtprüfung; 45 erzeugte Bilder, 9 nicht unterstützte Zellen.** Keine automatisch gemessene Qualitätsrangfolge, keine Verallgemeinerung über diese Eingaben und kein Vergleich des vollständigen interaktiven Systems. Die relative Geschwindigkeit gilt für die dokumentierten Inferenzprofile, einschließlich NF4/BF16 auf T4.

## Kompakte Abbildung mit einzelnen Laufzeiten

Auf Wunsch wurden genau diese drei Beispielpaare zusammengeführt: **05026/M01**, **05563/M02**, **05960/M03**. Die Abbildung zeigt je Zeile das passende Original und die sechs Verfahren. Unter jedem Ergebnis steht die tatsächliche Zeit dieses Falls, nicht der über mehrere Fälle berechnete Median. Drei nicht unterstützte Bartzellen sind als N/A markiert. MaskGAN-Zeiten mit/ohne bereits berechnete Segmentierung sind getrennt gekennzeichnet.

Exporte: [PNG](../../../.cache/methods-comparison-20261218/poster-three-examples.png), [PDF](../../../.cache/methods-comparison-20261218/poster-three-examples.pdf), [SVG](../../../.cache/methods-comparison-20261218/poster-three-examples.svg), [ausgewählte CSV-Zeilen](../../../.cache/methods-comparison-20261218/poster-three-examples.csv). Neu erzeugen mit:

```powershell
.venv/Scripts/python.exe evaluation/reports/methods-comparison-20261218/plot_three_examples.py
```

Die gemeinsame T4 ist eine sinnvolle konstante Hardwarebasis. Die Abbildung dokumentiert ausdrücklich die vorhandenen Profile und ihre unterschiedlichen internen Auflösungen und Schrittzahlen. Eine andere GPU ist für diesen Vergleich nicht erforderlich.

**BF16 einfach erklärt:** BF16 (bfloat16) und FP16 sind unterschiedliche 16-Bit-Zahlenformate für Berechnungen. NF4 beschreibt dagegen die komprimierte Speicherung von Modellgewichten. Deshalb kann ein FLUX-Lauf gleichzeitig NF4-Gewichte und BF16-Berechnungen verwenden. Dass ein Datentyp in PyTorch funktioniert, bedeutet noch nicht, dass die T4 ihn nativ beschleunigt.

Zum tatsächlichen Prüfen auf derselben T4 gibt es das eigenständige [Diagnosenotebook](../../notebooks/t4_precision_check_colab.ipynb). Es benötigt nur die vorhandene Colab-Torch-Installation und lädt keine Gewichte. Es protokolliert GPU, native BF16-Abfrage, bisherige automatische Auswahl und synchronisierte synthetische FP16/BF16-Matrixzeiten. Die exportierte JSON erlaubt die anschließende Einordnung. Lokal ist Torch nur als CPU-Build vorhanden; deshalb wurden hier keine GPU-Zeiten dieses neuen Tests gemessen. Die Diagnose wurde lokal auf CPU sowie mit kontrollierten Abfragen geprüft. Ein Mikrobenchmark belegt weiterhin keinen bestimmten FLUX-Geschwindigkeitsgewinn; dafür wäre ein eigener Modellvergleich bei unverändertem Prompt und Seed nötig.

## Nachtrag: ausgeführte T4-Präzisionsdiagnose

Der anschließend bereitgestellte [Diagnosebericht](../../model_stuff/t4-precision-report.json) wurde auf einer Tesla T4 mit Compute Capability 7.5 ausgeführt. Alle vier Messungen liefen vollständig durch und lieferten endliche Zahlen. Je Messung wurden drei Aufwärmdurchläufe und zehn zeitlich gemessene Matrixmultiplikationen verwendet; die folgenden Werte sind Mediane synchronisierter CUDA-Ereignisse. Die gespeicherten Quotienten wurden unabhängig nachgerechnet.

| Quadratische Matrixgröße | FP16 | BF16 | BF16-Zeit / FP16-Zeit |
| --- | ---: | ---: | ---: |
| 1024 × 1024 | 0,201 ms | 1,581 ms | 7,87 |
| 2048 × 2048 | 1,013 ms | 11,141 ms | 11,00 |

`is_bf16_supported()` meldet `true`, die Abfrage mit `including_emulation=False` dagegen `false`. Damit wählt der bisherige FLUX-Adapter tatsächlich BF16, obwohl es auf dieser GPU nicht nativ unterstützt wird. Die Diagnose belegt für diese Matrixoperationen einen deutlichen Laufzeitnachteil. Sie macht das Rechenformat zu einem begründeten Ansatzpunkt für eine weitere FLUX-Messung, bestimmt aber weder den Anteil dieses Nachteils an den bisherigen Bildlaufzeiten noch die Beschleunigung eines vollständigen NF4-Modells.

Die Diagnose verwendet Torch 2.11.0+cu128 und Diffusers 0.39.0 wie die Bildläufe, aber Transformers 5.13.1 statt 4.57.6; `bitsandbytes` ist im Diagnosebericht nicht als installiert aufgeführt. Sie lädt keine Modelle und prüft keine NF4-Kernel. Aus dem Faktor 7,87–11,00 darf deshalb keine entsprechend verkürzte FLUX-Bildzeit berechnet werden. Auch die endlichen Ergebnisse der kleinen Matrizen belegen noch keine numerische Stabilität eines FP16-Textencoders oder Bildmodells.

Für die nächste Modellmessung ist ein getrennt gekennzeichnetes FP16-Profil auf derselben T4 sinnvoll: gleiche Modellrevision, Quantisierung, Eingabe, Maske, Prompt, Seed, Schrittzahl und Paketversionen wie beim BF16-Lauf; Textembeddings auf endliche Werte prüfen und erzeugte Bilder vergleichen. Die bisherigen Zeiten und Bilder bleiben als Ergebnisse des dokumentierten NF4/BF16-Profils erhalten. Für das Poster weiterhin dieses Profil ausdrücklich nennen und keine allgemeine FLUX-Geschwindigkeitsrangfolge behaupten.

## Nachrechnen

```powershell
.venv/Scripts/python.exe evaluation/reports/methods-comparison-20261218/reproduce.py
```

Das Skript liest nur die vorhandenen ZIPs und erzeugt `analysis.json`, `runtime-summary.csv` und `verified-cases.csv`. Es führt keinen enthaltenen Code aus, lädt keine Gewichte und ersetzt keine gespeicherten Modellantworten.
