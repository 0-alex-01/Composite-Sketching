# MaskGAN – Änderungen, Entscheidungen und Testprotokoll

## Erweiterung: Augen unabhängig in Größe und Position ändern

Neue Datei `edit_eye.py`: `left-eye` entspricht Klasse 4, `right-eye` Klasse 5.
`--eye-width`/`--eye-height` skalieren die einzelne Augen-Klassenfläche um ihr
Bounding-Box-Zentrum; Faktoren 0.5–1.5, Standard 1.0. `--eye-shift-y` verschiebt
die Zielmaske um ganze Pixel bei 512×512, negativ nach oben, positiv nach unten
(-32..32, Standard 0). Größe und Position dürfen kombiniert werden. Entfernte
Augenpixel werden Haut. Bei reiner Verkleinerung ohne Verschiebung darf die
Augenfläche ausschließlich schrumpfen, einschließlich Erhalt von Segmentierungslücken.

Die neue Klasse darf nur Haut/eigene Augenklasse belegen. Andere Augen,
Augenbrauen, Brille, Nase usw. bleiben geschützt. Tatsächliche Kollisionen,
fehlendes Auge, Verschwinden der Klasse oder Bildrandüberschreitung führen zu
einem Fehler. Eine Augenbraue wird nicht mitverschoben. Der Generator bleibt
unverändert; die Klassenmaskenmanipulation garantiert keine gute Augenrekonstruktion.

Der bestehende lokale Ablauf übernimmt die Vereinigung von alter/neuer Position
mit Rand/Übergang und schützt andere Klassen in beiden Karten. Lokales Compositing
ist für Augen automatisch aktiv; Nasen- und Lippenverhalten bleibt bestehen.
Falsch zugeordnete CLI-Parameter werden abgewiesen. Modellgewichte unverändert.
`eye_selection.png` zeigt beide ursprünglichen Augenlabels gelb und den gewählten
Zielrahmen cyan, da Klassenbezeichnungen nicht mit einer Bildschirmhälfte
verwechselt werden sollen. Metadaten speichern Augenfaktoren und Verschiebung;
Pixelmetriken und Bewertungsbogen unterscheiden beide Augen.

Synthetische Tests prüfen beide Seiten, Verkleinerung/Vergrößerung, Richtung und
Flächenerhalt einer Verschiebung, alte/neue Übernahmeregion, Schutz von anderem
Auge/Augenbrauen/Nase, Randfehler und Klassenkollisionen. Der simulierte manuelle
CLI-Test prüft beide Augen mit zwei Seeds, lokale Ausgabe, Vorschau und Metadaten.
Keine neuen Modellläufe auf Nutzerbildern gestartet; visuelle Prüfung bleibt manuell.
Validierung: **15/15 MaskGAN-Codeprüfungen bestanden**; `git diff --check` ohne Fehler.

## Erweiterung: Oberlippe und Unterlippe einzeln bearbeiten

`--feature upper-lip` wählt Klasse 11, `--feature lower-lip` Klasse 12.
Klasse 10 ist Mundinnenraum. Die vorhandene Facer-Übersetzung unterscheidet
`ulip` und `llip` bereits. Es war keine Änderung der Modellgewichte nötig.
Neue Datei `edit_lip.py`: `--lip-height` ändert die Dicke, `--lip-width` die Breite,
jeweils Faktor 0.5–1.5 und Standard 1.0. Breite wird mittig skaliert. Die
Oberlippe bleibt pro Bildspalte am unteren Lippenrand verankert, die Unterlippe
am oberen; die Dickenänderung folgt der segmentierten Kontur und wächst vom
Mund weg. Dies bleibt eine einfache 2D-Heuristik. Entfernte Pixel werden Haut.
Kollisionen mit anderen Klassen und fehlende Lippen werden als Fehler gemeldet.

`local_feature_mask` verallgemeinert das lokale Compositing. Es übernimmt nur
Haut und die jeweils gewählte Klasse in beiden Masken; andere Lippe und
Mundinnenraum bleiben selbst bei breitem Rand gesperrt. `local_nose_mask` bleibt
als kompatible Nasenfunktion erhalten. Lippenläufe aktivieren Compositing immer,
damit die Einschränkung auf eine Lippe nicht an einem vergessenen `--local` hängt.
Die rohe Generation wird separat gespeichert; sie hat keine solche Einschränkung.
Nase und Lippen lassen sich nicht versehentlich mit Größenfaktoren im selben
Aufruf verändern. Die CLI wählt eine Klasse pro Lauf. Pixelgleichheit gilt
gegenüber dem vorbereiteten 512×512-Original und hängt von korrekten Labels ab.

Metadaten enthalten Merkmal, Klassen-ID und Lippenfaktoren; Metriken werden
zusätzlich für Oberlippe, Unterlippe und Mundinnenraum getrennt ausgegeben.
Tests mit synthetischen Daten prüfen beide Lippen, dünner/dicker, Verankerung,
Breitenänderung, Klassenkollisionen, fehlende Klassen, Schutz der anderen Lippe
und des Mundes sowie den CLI-Ablauf mit zwei Seeds. Keine neuen Modellläufe auf
Nutzerbildern ausgeführt; die visuelle Modellqualität bewertet der Nutzer selbst.
Aktueller Prüfstand: **11/11 MaskGAN-Tests bestanden**, `git diff --check` ohne Fehler.

### Korrektur: falsche Kollision beim Dünnermachen

Der Nutzer meldete einen `ValueError` beim Lauf für `05370.png`, Unterlippe mit
Höhenfaktor 0.7. Die Meldung entsteht in `edit_lip`, vor der Modellinferenz.
Die ursprüngliche Implementierung verankerte die ganze Lippe an einer einzigen
horizontalen Bounding-Box-Kante. Bei gekrümmten Lippen verschob eine Skalierung
dadurch Teile der Maske in den Mundinnenraum, sogar bei Verkleinerung. Dieser
Fehler war mit mehreren bereits gespeicherten Klassenmasken reproduzierbar.

Korrektur: horizontale Skalierung getrennt durchführen und die Dicke pro Spalte
am jeweiligen inneren Lippenrand verankern. Reines Dünnermachen ohne Breitenänderung
darf nur eine Teilmenge der alten Lippenklasse liefern; dies erhält auch kleine
Lücken einer unvollkommenen Segmentierung. Tatsächliche Kollisionen bei Wachstum
oder Breitenänderung werden weiterhin abgewiesen; die Fehlermeldung nennt jetzt
betroffene Klassen-IDs und Pixelzahlen.

Validierung: Ober- und Unterlippe mit Höhenfaktoren 0.7 und 0.9 auf sechs bereits
gespeicherten Bildmasken geprüft: **24/24 erfolgreich**, keine neuen Modellläufe.
Für `05370.png` lag keine gespeicherte Maske vor; der genaue Nutzerlauf wurde
nicht erneut generiert. Ein zusätzlicher synthetischer Regressionstest deckt
gekrümmte Lippen und ein Loch in der Segmentierung ab. Der Testsatz umfasst nun
zwölf Tests. Die `timm`-/`torch.jit.load`-FutureWarnings waren nicht die Abbruchursache.

## Erweiterung: sichtbare Änderung auf die Nase begrenzen

Auf Nutzerwunsch ist lokales Compositing über `--local` ergänzt. Der Generator
und seine Gewichte bleiben unverändert. `local_edit.py` erzeugt eine zusätzliche
Alpha-Maske aus der Vereinigung der ursprünglichen und gewünschten Nasenklasse.
So wird auch die alte Kontur einer verkleinerten Nase ersetzt. Standard:
6 Pixel Rand und Gaussian-Übergang mit Radius 3 bei 512×512. Die Nasenfläche
wird vollständig übernommen, der Rand weich eingeblendet. Die Ausdehnung ist
begrenzt; außerhalb der um dreifachen Blur-Radius erweiterten Randfläche ist
Alpha exakt null. Beide Klassenkarten beschränken die Übernahme auf Haut/Nase,
damit korrekt segmentierte Augen, Lippen und andere Merkmale erhalten bleiben.
Eine falsche Segmentierung kann diese Schutzwirkung einschränken.

`result.png` ist mit `--local` die zusammengesetzte Ausgabe, ohne diese Option
weiter die vollständige Modell-Ausgabe. `result_raw.png` speichert die rohe
Generation. `edit_mask.png` dokumentiert die Übernahmegewichte und
`local_comparison.png` zeigt Original, rohe und lokale Ausgabe nebeneinander.
`run.json` protokolliert Rand/Blur, rohe und finale Metriken sowie die gemessene
Pixelgleichheit außerhalb der Alpha-Maske. Der Seedvergleich nutzt die finale
Ausgabe. Lokale Rekonstruktionen sind deshalb kein Nachweis einer besseren
Rekonstruktionsleistung des Generators; dafür die rohe Ausgabe betrachten.

Die Zusage unveränderter Pixel gilt relativ zu `original_512.png`, nicht relativ
zur ursprünglichen höher aufgelösten Eingabedatei. Farb- und Lichtunterschiede
innerhalb der übernommenen Nase sowie Übergänge können weiterhin sichtbar sein.

Validierung ohne neue Modellläufe auf Nutzerbildern: synthetische Bilder prüfen
die alte/neue Nasenvereinigung, weiche und harte Kanten, Schutz von Augen/Lippen,
exakte Originalpixel außerhalb der Maske und ungültige Eingaben. Der simulierte
CLI-Test prüft den lokalen Ablauf mit zwei Seeds und die zusätzlichen Dateien.
Der aktuelle MaskGAN-Testsatz umfasst neun Tests. Frühere Aussagen dieses
Protokolls zum fehlenden Compositing beschreiben den Stand vor dieser Erweiterung.

Stand: 11. November 2026. Ziel: ohne Training prüfen, wie stark MaskGAN ein Gesicht
bereits bei identischen Referenz- und Zielmasken verändert.

## Aktueller manueller Ablauf nach Nutzerkorrektur

Die eigenen Bilder aus `data/segmentation_test` sind der Hauptanwendungsfall.
`--image` wählt das Bild dynamisch. Ohne `--mask` segmentiert Facer das vorbereitete
512×512-RGB-Bild und die Labelnamen werden direkt nach MaskGAN übersetzt. Das
vermeidet veraltete oder einem anderen Foto zugeordnete Maskendateien. Keine
neuen Modellläufe werden durch Codex gestartet; die Tests führt der Nutzer aus.

`--nose-width` verändert optional die Nasenklasse. `--seeds 42 123` wiederholt
die Inferenz mit denselben einmal erzeugten Masken und protokolliert einen
Pixelvergleich. Im tatsächlich verwendeten GlobalGenerator-Pfad gibt es keinen
Noise-/Latent-Eingang oder aktiven Dropout; alle initialisierten Modellgewichte
werden strikt ersetzt. Verschiedene Seeds sollten deshalb dieselbe Ausgabe
liefern. Zufall im ungenutzten VAE-/Trainingscode ist dafür nicht relevant.
GPU-Nichtdeterminismen sind möglich, aber keine kontrollierte Variation.

Eine MaskGAN-Zielmaske ist eine semantische vollständige Klassenkarte, keine
binäre Inpainting-Freigabe. Der Decoder erzeugt das gesamte RGB-Bild; es gibt
keine Pixelsperre außerhalb der Nase. Der vorhandene FLUX-Code erhält solche
Pixel dagegen durch explizites Compositing. Diese Funktionen nicht gleichsetzen.

Auf Wunsch des Nutzers gelöscht: der von Codex erzeugte Ergebnislauf
`20261111T124938_631877Z` sowie `05204_maskgan_512.png`, `0_narrow.png` und
`0_wide.png` unter `data/maskgan/inputs`. Originalbilder und bestehende
Segmentierungsmasken wurden erhalten. Die folgenden früheren Modellmessungen
sind nur ein historisches Protokoll; die zugehörigen Ergebnisse liegen nicht
mehr im Dateisystem. Gewichte und Code bleiben als Grundlage manueller Tests.

Nach der Umstellung: **7/7 MaskGAN-Codeprüfungen bestanden**. Der neue Test
verwendet ein temporäres synthetisches Bild und simulierte Segmentierung/Inferenz;
er prüft einmalige Maskenerzeugung, beide Seeds, Rekonstruktion und Nasenänderung
sowie gespeicherte Vergleichsmetadaten. Temporäre Dateien werden entfernt.
Keine neue echte Segmentierung oder MaskGAN-Inferenz auf Nutzerbildern ausgeführt.

## Herkunft und unveränderte Referenz

- Repository: https://github.com/switchablenorms/CelebAMask-HQ
- Heruntergeladener Commit: `3f6c45df5e67130568f9459f24f8d6a5ff836d30`.
- Unveränderte Kopien: `original/demo.py`, `original/pix2pixHD_model.py`,
  `original/base_model.py`, `original/networks.py`.
- Der ursprüngliche Aufruf steht in `demo.py`, Methode `edit()`:
  `model.inference(mask_m, mask, img)`; `mask_m` ist das Ziel.
- Der neue Aufruf lautet weiterhin
  `model.inference(target_mask, original_mask, original_image)`.
- `original/networks.py` wird direkt wiederverwendet. Die Generatorarchitektur
  wurde weder neu entworfen noch trainiert. Alte Trainings-, VAE- und GUI-Pfade
  werden nicht verwendet und sind nicht für modernes PyTorch portiert.

## Portierungsentscheidungen

| Alter Pfad / Problem | Neuer Pfad / Begründung |
| --- | --- |
| `Variable(..., volatile=True)` und versionsabhängiges `no_grad` nur für 0.4 | `@torch.inference_mode()` für jeden Modellaufruf; kein Autograd-Graph |
| `torch.cuda.FloatTensor` und `.cuda()` fest eingebaut | One-Hot- und Bildtensoren explizit auf CPU oder CUDA |
| GUI, globale `model`-Variable, PyQt5/OpenCV | Eigenständiger Wrapper und CLI, Laden einmal für mehrere Bilder |
| `TestOptions.parse()` und globale Prozessargumente | Explizite Parameter; Generatorwerte wie Original und mitgeliefertes `opt.txt` |
| Mehrstufiges, teilweise stilles Laden kompatibler Parameter | `weights_only=True`, `map_location='cpu'`, `load_state_dict(strict=True)`; Fehler bricht ab |
| Masken als 3 gleiche Kanäle, ToTensor und Rückskalieren ×255 | Integer-IDs direkt nach One-Hot `[1,19,512,512]`; gleiche Klasseninformation |
| Bildnormalisierung mit Mittelwert/Std 0.5 | RGB `/127.5 - 1`, somit derselbe Wertebereich `[-1,1]` |
| GUI-Ausgabe und auskommentiertes JPEG-Speichern | Verlustfreie PNGs, normiertes Original, fester Differenzfaktor und JSON-Metadaten |
| Kein ausdrücklicher Evaluierungsmodus | `.eval()`; AdaIN-Zuweisung der Originalarchitektur bleibt erhalten |

Die Generation erfolgt als float32 mit 19 Klassen, `ngf=64`, vier Downsampling-
Stufen, vier ResNet-Blöcken und InstanceNorm. Diese Werte stimmen mit `opt.txt`
aus dem Checkpoint-Archiv überein. Die Ausgabe wird wie in der Demo nach
`(x+1)*127.5` in uint8 umgewandelt, zusätzlich explizit auf 0–255 begrenzt.
Außerhalb der Nase werden keine Originalpixel nachträglich eingesetzt.

## Downloadproblem und Lösung

Der erste Git-Download war durch die Netzwerkbeschränkung blockiert. Der nach
der erneuten Nutzeranweisung freigegebene Download war erfolgreich.

Der offizielle Drive-Link liefert **ein ZIP-Archiv**, nicht direkt Generatorgewichte.
Das anfängliche Ablegen unter `.pth` führte beim realen Laden zu:
`RuntimeError: Expected hasRecord("version") to be true, but got false`.
Die ZIP-Inhaltsliste zeigte Generator, Blender, Discriminator und `opt.txt`.
Lösung: Archiv als `maskgan_checkpoints.zip` behalten und mit
`prepare_checkpoint.py` nur den Generator und `opt.txt` entpacken. Der zweite
Ladeversuch mit der tatsächlich entpackten Datei funktionierte strikt vollständig.
`gdown` wurde über `uv tool run` separat verwendet, ohne die Projektabhängigkeiten
oder die bestehende FLUX-Umgebung zu verändern.

Nachvollziehbare SHA-256-Werte der hier bezogenen Dateien (keine unabhängige
Signaturprüfung):

```text
ZIP: d0bfce8f32da9693e438057a38d8461caa5f62e45bdcf874ea756b28a50dac50
G:   8e6483cf57e8440cf434696349eef293bee889ef853a0400d1e25cb2fd7d54d3
```

## Facer → MaskGAN

Geprüft gegen die installierte Facer-Datei `face_parsing/farl.py` sowie die
offizielle MaskGAN-Datei `face_parsing/Data_preprocessing/g_mask.py`.
Die Übersetzung in `labels.py` erfolgt per Name und Lookup-Tabelle.

| Facer-Name | Facer-ID (`celebm/448`) | MaskGAN-ID / Name |
| --- | --- | --- |
| background | 0 | 0 background |
| neck | 1 | 17 neck |
| face | 2 | 1 skin |
| cloth | 3 | 18 cloth |
| rr / lr | 4 / 5 | 9 r_ear / 8 l_ear |
| rb / lb | 6 / 7 | 7 r_brow / 6 l_brow |
| re / le | 8 / 9 | 5 r_eye / 4 l_eye |
| nose | 10 | 2 nose |
| imouth | 11 | 10 mouth |
| llip / ulip | 12 / 13 | 12 l_lip / 11 u_lip |
| hair | 14 | 13 hair |
| eyeg | 15 | 3 eye_g |
| hat | 16 | 14 hat |
| earr | 17 | 15 ear_r |
| neck_l | 18 | 16 neck_l |

Keine geometrische Spiegelung. Die Namenszuordnung ist keine Prüfung der
automatisch erkannten Grenzen; besonders kleine Augen-/Lippenregionen visuell
kontrollieren. Die vorhandene vollständige `05204.pt` wurde erfolgreich nach
`data/maskgan/inputs/05204_maskgan_512.png` übersetzt und mit Nearest verkleinert.
Der binäre Nasenmasken-Workflow für FLUX ist hierfür nicht geeignet.

## Tatsächlich ausgeführte Modelltests

Umgebung: PyTorch `2.14.1+cpu`, Torchvision `0.29.1+cpu`, CUDA nicht verfügbar.
Kein Bibliotheksupgrade. Alle vier offiziellen Paare wurden mit identischen
Masken und dem echten Checkpoint durchgerechnet. Ergebnisse:
`data/maskgan/results/20261111T124938_631877Z/sample_0` bis `sample_3`.

| Beispiel | Inferenz ca. Sekunden | MAE gesamt | MAE Haut | MAE Augen | MAE Mund |
| --- | --- | --- | --- | --- | --- |
| 0 | 3.3 | 23.40 | 16.10 | 23.63 | 21.30 |
| 1 | 3.9 | 16.88 | 22.25 | 39.99 | 18.45 |
| 2 | 3.7 | 17.92 | 15.29 | 26.81 | 19.16 |
| 3 | 3.9 | 23.00 | 15.16 | 30.57 | 17.25 |

MAE: mittlere absolute RGB-Kanalabweichung auf 0–255; Regionen aus der Originalmaske.
Gemessen am vorbereiteten 512-Pixel-Original. Die Laufzeiten enthalten den
Modellaufruf und Ausgabeumwandlung, nicht Modellladen und Dateispeicherung.

Die Vergleichsbilder von **0 und 1 wurden visuell geöffnet**:

- Beispiel 0: Haut wirkt geglättet und anders schattiert; Haare verlieren feine
  Strähnenstruktur. Augen-/Wimperndetails ändern sich. Lippenfarbe und Glanz
  ändern sich deutlich, obwohl keine Formänderung angefordert wurde.
- Beispiel 1: Haut- und Barttextur sowie Augen-/Blickdetails verändern sich.
  Haarvolumen und Randdetails werden ebenfalls anders rekonstruiert.
- Der Gesamteindruck bleibt jeweils als ähnliches Gesicht erkennbar; eine
  verlässliche Aussage über Identitätserhaltung lässt sich daraus nicht ableiten.
  Keine biometrische Identitätsmessung ausgeführt.
- Beispiele 2 und 3 sind technisch geprüft und quantitativ erfasst; ihre
  detaillierte visuelle Bewertung steht noch aus.

**Entscheidung:** Der technische Rekonstruktionstest funktioniert. Die
Rekonstruktion ist bereits ohne Maskenänderung sichtbar verändernd. Für ein
Projekt mit möglichst unveränderter Haut, Augen und Mund ist das eine relevante
Einschränkung. Deshalb noch keine Nasen-Edits als Qualitätsnachweis ausgeführt.
Das Skript dafür ist vorbereitet; zuerst die Baseline selbst visuell bewerten.
`review.md` pro Lauf bleibt für die eigene Bewertung ausdrücklich offen.

Die alte PyTorch-0.4/CUDA-Umgebung wurde nicht parallel aufgebaut. Somit ist
**keine numerische Gleichheit zwischen alter und neuer Laufzeit** nachgewiesen.
Nachgewiesen sind vollständiges Laden und echte endliche 512×512-Ausgaben unter
der aktuellen CPU-Umgebung. CUDA wurde nicht getestet.

## Automatisierte Prüfungen

- `python -m unittest discover -s tests -p test_maskgan.py -v`: **6/6 bestanden**.
  Geprüft: vollständige Labelzuordnung, geänderte Namensreihenfolge, ungültige
  Klassenkarten, Nasenänderung/Erhalt anderer Klassen, Tensorformat und Reihenfolge
  der Referenz-/Zielmasken ohne Gradienten, Abbruch bei inkompatiblen Gewichten.
- Gesamtsuite `python -m unittest discover -s tests -v`: **28/29 bestanden**.
  Ein Fehler im bestehenden Kontext-Notebook-Test:
  `test_diagnostic_notebook_code_syntax` erwartet `execution_count is None`,
  findet jedoch `24`. Kontext-Notebook und Test wurden hier nicht geändert;
  die gespeicherten Ausführungsstände bleiben erhalten.
- Die vier Original-Snapshots wurden byteweise mit dem heruntergeladenen Commit
  verglichen: alle unverändert. `git diff --check` ist ohne Befund.
- Die beiden Nasenmasken `data/maskgan/inputs/0_narrow.png` (0.8) und
  `0_wide.png` (1.2) wurden über die CLI erfolgreich vorbereitet. Noch keine
  Modellinferenz mit diesen geänderten Masken durchgeführt.
- Echte Modellläufe ergänzen diese Schnittstellentests; Mock-Tests allein wären
  kein Nachweis einer funktionierenden Portierung.

## Nächste Entscheidungspunkte

1. Die vier Rekonstruktionen bewerten: Haut, Identitätseindruck, Augen, Mund.
2. Falls für den Projektzweck akzeptabel, nur die Nasenbreite ändern (z.B. 0.8/1.2).
3. Edit sowohl gegen Original als auch gegen Rekonstruktion vergleichen: Änderungen
   durch die Grundrekonstruktion von zusätzlichen Edit-Effekten unterscheiden.
4. Danach weitere eigene, ausgerichtete Bilder mit übersetzten Facer-Masken prüfen.
   Das benötigt keine Trainingsphase und keinen vollständigen Datensatz.
