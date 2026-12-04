# Vollbart erzeugen: Bearbeitungsfläche und Bildaufbereitung

## Beobachtung und Ursache

Im Browser entstand auf `data/segmentation_test/05797.png` nur ein leichter
Kieferbart. Die gezeigte Bearbeitungsmaske ließ die Oberlippe und große Teile
der Wangen frei. Ein Vollbart im Text kann diese geschützten Pixel nicht
überschreiben. Der Bericht „außerhalb der Maske unverändert“ bestätigt den
Pixelschutz, nicht die Erfüllung der Bildbeschreibung.

Zusätzlich war unser geometrischer Bartvorschlag zu eng: Die obere Grenze
lag in der Mitte deutlich unterhalb der Unterlippe und bildete seitlich
schmale Streifen entlang des Kiefers. Das erzeugte auch bei Auswahl des ganzen
Barts unnötig viel unmarkierte Haut rund um den Mund. Der bisherige Standardtext
forderte außerdem nur einen kurzen, ordentlich gestutzten Bart an.

## Änderungen und Begründung

- **Größere zusammenhängende Bartfläche:** Die obere Begrenzung verläuft näher
  unter der Unterlippe und weiter oben auf den Wangen. Der Kiefer begrenzt die
  äußere Fläche weiterhin. Bei „Gesamter Bart inkl. Schnurrbart“ wird die
  Oberlippenfläche ergänzt. „Bart ohne Schnurrbart“ spart sie weiterhin aus.
  Das Lippenpolygon bleibt geschützt. Schwache Lanczos-Randpixel oberhalb der
  Schnurrbartkontur werden entfernt, damit daraus keine Bearbeitungsfreigabe
  an der Nasenunterseite entsteht. Metadaten: `layout_version: 2`.
- **Passende Vorgaben:** „Bart hinzufügen“ beschreibt einen dichten Vollbart
  auf Wangen, Kinn und Kiefer mit verbundenem Schnurrbart. Bei expliziter Wahl
  „Bart ohne Schnurrbart“ passt die Browser-Vorgabe dazu. Selbst eingegebene
  Beschreibungen werden beim Wechsel zwischen diesen beiden Bereichen nicht
  überschrieben, solange die Aufgabe gleich bleibt.
- **Maske im Inpainting-Panel sichtbar erklären:** Die aktuelle Pixelzahl und
  der ursprüngliche Bartbereich des Vorschlags stehen auch direkt beim Prompt.
  Pinseländerungen sind weiterhin möglich. Der Text erklärt, dass ein Prompt
  die erlaubte Fläche nicht vergrößert. Die rote Vorschau bleibt maßgeblich.
- **Mehr Auflösung für lokale Bartaufträge:** Für `add_beard`, `add_moustache`
  und `remove_beard` wird ein Ausschnitt um die gesamte Maske mit großzügigem
  Gesichtskontext verwendet. Er erhält die gewählte Auflösung von 512, 768 oder
  1024 Pixeln an der langen Seite, auch wenn dafür vergrößert werden muss. Die
  vorherige Verarbeitung verkleinerte lediglich das ganze Foto; kleine Gesichter
  konnten dadurch nur wenige Modellpixel beanspruchen. Das
  [SDXL-Inpainting-Modell](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1)
  wurde bei 1024 × 1024 trainiert. Ausschnitt und Vergrößerung sind eine daraus
  abgeleitete Verbesserungshypothese, deren Bildqualität noch auf GPU zu prüfen ist.
- **Unveränderter Pixelschutz:** Das generierte Bild wird auf die Größe des
  Ausschnitts zurückgerechnet und an der ursprünglichen Position eingefügt.
  Erst danach wird mit der unveränderten vollständigen Graustufenmaske über
  das Original zusammengesetzt. Der Kontext um die Maske ist keine zusätzliche
  Bearbeitungserlaubnis. `inference_crop`, `inference_size` und
  `preparation_version: 2` machen die Verarbeitung im Ergebnisauftrag sichtbar.
  Haar- und freie Aufträge behalten ihre bisherige Aufbereitung.

Es gibt keinen Modellwechsel, keine zusätzlichen Gewichte, keinen LLM-Aufruf
und keine automatische Erhöhung von Stärke oder Textbindung. Eine größere
Maske erlaubt allerdings mehr neu erzeugte Haut innerhalb des Bereichs. Dort
kann sich die Ähnlichkeit verschlechtern; Maske und Differenz vor Übernahme prüfen.

## Prüfung

53 Tests für Masken, Appearance, Inpainting, GPU-HTTP und Tunnel bestanden.
Die neuen Regressionstests prüfen Wangen und Kinn
statt bloßer Kieferstreifen, ausgesparte Lippen/Nase, optionalen Schnurrbart,
Kopfrotation, Ausschnitte am Bildrand, Auflösung kleiner Bearbeitungsflächen,
korrekte Rückplatzierung, weiche Masken und unveränderte Pixel außerhalb.
Die Diffusionsantwort wird für diese technischen Prüfungen ersetzt; sie sind
kein Test der tatsächlichen SDXL-Bartqualität.

```powershell
.venv/Scripts/python.exe -m unittest tests.test_beard_segmentation tests.test_appearance tests.test_appearance_inpainting tests.test_appearance_gpu tests.test_gpu_tunnel
```

Ein echter Headless-Edge-Lauf auf `05797.png` prüfte zusätzlich die neue
Vollbartvorgabe, Umschalten mit/ohne Schnurrbart, Erhalt eigener Beschreibungen,
die sichtbare Maskenauswahl und eine echte MediaPipe-Erstellungsmaske. Die
vollständige Übertragung über zwei lokale HTTP-Dienste, Fortschritt, drei
Bildansichten, exakte Maskenübernahme, Downloads, ZIP-Alternative, zweiter
Durchlauf mit derselben Pipeline, Arbeitsbildübernahme, Trennen und mobile
Darstellung funktionierten ohne JavaScript-Fehler. Canvas-Auslesen und
Canvas-Export waren dabei absichtlich gesperrt. Mit ersetzter Diffusionsantwort
änderten sich 81.657 Pixel; außerhalb der Maske blieb das Bild exakt gleich.
Das Ergebnis ist ausschließlich ein technischer Ablaufnachweis.

Vier echte MediaPipe-Läufe verglichen alte und neue Vollbartvorschläge bei
Standardgröße und ohne Randzugabe:

| Bild | Vorher: Pixel mit Maskenwert > 0 | Jetzt |
|---|---:|---:|
| `05797.png` (gezeigter Mann) | 55.706 | 81.703 |
| `05102.png` | 64.018 | 92.277 |
| `05555.png` | 64.847 | 86.907 |
| `05992.png` | 87.748 | 112.771 |

Alle vier Masken wurden visuell geprüft; die Lippen blieben vollständig
ausgespart. Diese Prüfung betrifft ausdrücklich den **Erstellungsmodus**.
Die bekannte falsche YOLO-Barterkennung auf `05555.png` wird dadurch nicht behoben.
Temporäre Vergleichsbilder und Messungen liegen unter
`.cache/beard-segmentation/full-beard-v2/`. Nutzerbilder wurden nicht verändert.

## Erneut im Browser testen

1. Lokalen Server neu starten und Browser mit `Strg+F5` neu laden:
   `.venv/Scripts/python.exe -m src.appearance`.
2. „Bart hinzufügen“ wählen, oben „Fläche zum Hinzufügen erstellen“ und
   **„Gesamter Bart inkl. Schnurrbart“** kontrollieren. Die Fläche neu erstellen;
   eine alte gespeicherte oder importierte Maske ändert sich nicht automatisch.
3. Wangen, Kinn und Oberlippenbereich müssen rot markiert sein. Lippen bleiben frei.
   Für einen über die Kieferkontur hinausstehenden längeren Bart die zusätzliche
   Fläche ausdrücklich mit dem Pinsel freigeben.
4. Für die neue Ausschnittaufbereitung das aktualisierte
   `notebooks/appearance/appearance_gpu_service.ipynb` in derselben
   Appearance-Laufzeit öffnen. Bei laufendem SDXL zuerst den Auftrag abwarten.
   Quellpaket-/Dienstzellen und Modellzelle ausführen: Die vorhandene Pipeline
   wird wiederverwendet; kein Laufzeitneustart erforderlich. Tunnel erneut
   starten und die ausgegebene Adresse mit Verbindungscode lokal eintragen.
   Ohne dieses Update funktionieren neue Masken und Prompts bereits, der alte
   GPU-Dienst arbeitet aber noch ohne den neuen Ausschnitt.
5. Zunächst denselben Seed 42 und dieselben übrigen Parameter verwenden.
   Erst danach beispielsweise Seed 43 vergleichen. Das Ergebnis zwischen diesen
   Vergleichsläufen nicht als Arbeitsbild übernehmen.

Ob SDXL nun einen überzeugenden Vollbart erzeugt, muss der nächste echte GPU-Test
zeigen. Es wird hier keine erfolgreiche Modellgenerierung behauptet.
