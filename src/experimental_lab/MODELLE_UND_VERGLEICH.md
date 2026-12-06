# Modelle für die nächste Versuchsreihe

Recherche: 4. Dezember 2026. Die Auswahl ist eine technische Vorauswahl aus
Primärquellen, kein Qualitätsranking auf unseren Bildern. Keine neuen
Modellgewichte wurden dafür installiert oder ausgeführt.

| Aufgabe | Kandidat und Quelle | Konsequenz für diesen Prototyp |
|---|---|---|
| Haare anhand einer Beispielfrisur | [HairFastGAN, offizielle Implementierung](https://github.com/AIRI-Institute/HairFastGAN) | Spezialisiert auf Frisurtransfer: Gesicht, Formreferenz und Farbreferenz. Passt zu einer späteren Referenzbildauswahl; kein direkter Ersatz für „noch etwas länger“ als reinen Textwunsch. |
| Textgesteuertes Füllen / Erweitern | [FLUX.1 Fill dev, Modellkarte](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) | Weiterer Inpainting-Kandidat. 12 Milliarden Parameter und zugangsbeschränkte Gewichte unter eigener Lizenz; Speicherbedarf muss tatsächlich geprüft werden. Keine Zusage, dass es in dieselbe kleine GPU-Laufzeit wie SDXL passt. |
| Brille samt Schatten entfernen | [take-off-eyeglasses, CVPR 2022](https://github.com/StoryMY/take-off-eyeglasses) | Gesichtsspezifische Alternative. Gewichte und Inferenzcode sind verlinkt; in isolierter Umgebung gegen dieselben Brillenfälle testen, besonders Augenform, Schatten und Identität. |
| Allgemeine Objektentfernung | [LaMa, offizielle Implementierung](https://github.com/advimman/lama), [Inpaint Anything](https://github.com/geekyutao/Inpaint-Anything) | Maske plus kontextbasierte Vervollständigung; Inpaint Anything kombiniert Segmentierung und Inpainting. Sinnvoller Gegenversuch für kleine Rahmen-/Hut-/Hautflächen, kein Textwerkzeug für einen bestimmten neuen Bartstil. |
| Echte anatomische Ohrlandmarken | [55-Punkte-CNN](https://github.com/kbulutozler/ear-landmark-detection-with-CNN), [Ear Landmarker](https://github.com/shameem4/Ear_Landmarker) | Andere Topologie und teils eigenes Ohr-Detektions-/Crop-System. Vor Einbau müssen Punktbedeutung, Spiegelung, Zuschnitt, Lizenz und Gewichte geprüft werden. Acht Punkte aus FaRL heißen deshalb vorerst ausdrücklich Konturschätzungen. |

HairFastGAN benötigt laut Projektdokumentation eine NVIDIA/CUDA-Umgebung und
Referenzbilder. Für die Zielbedienung wäre ein neues Feld „Beispielfrisur“ nötig;
das Modell nur unter einem Textfeld auszutauschen würde den Eingabevertrag
verfehlen. Referenz-, Text- und Farbtreue sind getrennte Bewertungskriterien.
[Quelle](https://github.com/AIRI-Institute/HairFastGAN).

Beim 55-Punkte-CNN beruhen die angegebenen Daten hauptsächlich auf rechten
Ohrbildern; Spiegelung/Rotation gehören zum beschriebenen Datenaufbau. Der
neuere Ear Landmarker besitzt wiederum eine eigene Detektions- und
Normalisierungskette. Einzelne Gewichte ohne passende Vorverarbeitung zu
übernehmen wäre kein belastbarer Landmarkenadapter.
[CNN-Quelle](https://github.com/kbulutozler/ear-landmark-detection-with-CNN),
[Landmarker-Quelle](https://github.com/shameem4/Ear_Landmarker).

Im Repository existieren außerdem schon ein
[FLUX-Fill-Adapter](../inpainting/inpainting_utils.py) und eine
[Kontext-Versuchsreihe](../kontext/README.md). Diese werden nicht dupliziert.
Kontext ist ein bild-/textgesteuerter Editor ohne denselben Maskeneingang; seine
Rohänderungen müssen deshalb sichtbar mitbewertet werden. Das neue
`compare_models`-Werkzeug speichert Raw und geschütztes Composite getrennt.

## Konkreter Versuchsplan

1. **SDXL-Referenz abschließen:** kontrollierte Masken, drei Seeds pro Prompt,
   dieselben Bildpixel und Parameter. Erst prüfen, ob der Fehler bereits in der
   Maske liegt. Drei unpassende Masken bleiben auch mit anderen Seeds unpassend.
2. **Gläserentfernung:** eine dünne Rahmenbrille, eine dunkle starke Brille und
   ein Bild mit Reflexion/Schatten. SDXL gegen das spezialisierte Verfahren
   vergleichen. Augenform und Blickrichtung höher gewichten als glatte Haut.
3. **Haare:** ein Bild mit freiem Haaransatz, eins mit Kopfband, eins mit
   Schultern und genügend freier Fläche. HaarFastGAN nur mit dokumentierter
   Form-/Farbreferenz vergleichen. Textverlängerung zweimal auf demselben
   übernommenen Bildstand testen.
4. **Narbe / kleines Entfernen:** kleine manuelle Maske zuerst. Lage, Hauttextur,
   Anschluss und Nebenänderungen erfassen. Bei Entfernung wird verdeckte Haut
   plausibel erzeugt; ihre ursprüngliche Beschaffenheit lässt sich daraus nicht
   rekonstruieren.
5. **FLUX Fill:** den vorhandenen getrennten Versuchsweg nutzen, mit bewusster
   Lizenz-/Zugangsentscheidung und gemessenem Speicher. CPU-Offloading ist eine
   mögliche Speicherstrategie, keine Garantie für das Passen beliebig großer
   Modelle. [Diffusers-Speicherdokumentation](https://huggingface.co/docs/diffusers/optimization/memory).
6. **Ohrmodell:** zunächst zehn manuell kontrollierte sichtbare Ohren in mehreren
   Posen und beide Bildseiten. Topologiemapping der acht Editorpunkte festhalten;
   Tragus/Läppchen anhand menschlicher Referenzpunkte messen. Erst danach als
   Alternative zur segmentierten Kontur freigeben.

Für alle Vergleiche gleiche Eingabe und gewünschte Fläche sichern. Modellnative
Parameter getrennt protokollieren: identische numerische Guidance-Werte bedeuten
bei verschiedenen Architekturen nicht dieselbe Steuerung. Eine behauptete
Verbesserung braucht echte Bilder, nicht nur erfolgreiche Softwaretests.

## Was bereits vorbereitet ist und was offen bleibt

Vorbereitet sind die Laboraufgaben, korrigierbare Masken/Konturen, drei Seeds,
direkter SDXL-Transport, ein gebündelter Offlineweg, Auswahlprotokoll sowie der
modellunabhängige Raw-/Composite-Vergleich. Das ermöglicht getrennte Tests von
Sprache, Werkzeugzuordnung, Maske und Bildmodell.

Nicht behauptet werden ausgeführte HairFastGAN-/LaMa-/Brillenspezialisten-Läufe,
ein getestetes neues Ohrlandmarkenmodell oder universell gute Narben und
Frisuren. Diese Modelle sind recherchierte Kandidaten. Ein neuer Adapter muss
Modellherkunft/Revision, passende Vorverarbeitung, Parameterschema und denselben
Pixel-/Bildstandschutz nachweisen, bevor er den bisherigen SDXL-Dienst ersetzt.
