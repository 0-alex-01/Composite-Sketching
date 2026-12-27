# Bart- und Haarerkennung absichern, getrennt vom LLM

Branch `feature/appearance-validation-actions`, Stand 1. Dezember 2026.
`main` bleibt unverändert. Sprachtests und Werkzeugadapter sind getrennt
in [face_actions](../face_actions/README.md) dokumentiert.

## Warum größere Masken nicht generell besser sind

Beim **Hinzufügen** neuer Haare muss die Bearbeitungsfläche auch bisher kahle
Haut bzw. gewünschten zusätzlichen Raum abdecken. Eine reine Erkennungsmaske
kann auf bartloser Haut keinen zukünftigen Bart vorhersagen. Dafür gibt es
unseren MediaPipe-Vorschlag, Größenregler, Randzugabe und Pinsel.

Beim **Entfernen** oder **Färben** gibt eine vergrößerte Maske dagegen zusätzliche
Haut, Hut, Schmuck oder Hintergrund zur Änderung frei. Ein falscher Treffer wird
dadurch nicht richtiger. Der Bildausschnitt für das Diffusionsmodell darf mehr
Kontext enthalten, ohne diese Pixel auch zur Bearbeitung freizugeben.

Deshalb bleiben Erkennung, Erstellungsfläche, Modellkontext und tatsächliche
Bearbeitungsmaske getrennt. Es gibt keine pauschale automatische Vergrößerung
aller Erkennungsmasken.

## Umgesetzte Absicherung

1. YOLOs Kandidatenschwelle bleibt standardmäßig **0,25**. Echte schwache Bärte
   werden nicht durch einen höheren pauschalen Ablehnungswert aussortiert.
2. Unter Score **0,70** heißt der Vorschlag `uncertain`; darüber `plausible`.
   Diese Grenze steuert nur die Kennzeichnung, nicht das Behalten der Maske.
   Modellkonfidenz ist kein kalibrierter Nachweis vorhandener Barthaare.
3. Ein Kandidat muss mindestens 20 Prozent seiner Fläche unterhalb der
   Nasenunterseite mit etwas Spielraum besitzen. Die Grenze wird aus MediaPipe
   und der Mundbreite bestimmt, folgt also der Kopfneigung. Fast ausschließlich
   oberhalb liegende Kopfhaare werden abgewiesen. Bestehende Konturen echter
   Bartkandidaten werden dabei nicht pauschal abgeschnitten. Das ist eine
   anatomische Plausibilitätsregel, kein neuer Bartklassifikator.
4. FaRL-Haarvorschläge erhalten Fläche und mittlere Klassenwahrscheinlichkeit
   sowie Anteil der Pixel unter 0,60. Sehr kleine/große oder schwache Flächen
   werden als unsicher gekennzeichnet, bleiben aber korrigierbar. Fehlende
   Haarfläche und nicht eindeutige Gesichtserkennung erzeugen keine Ersatzmaske.
5. **Alle automatisch erkannten Haar- und Bartmasken brauchen eine ausdrückliche
   Prüfung.** Dies gilt auch für hohe Scores. Ein Häkchen allein im Browser ist
   nicht die Absicherung: Das Backend erzeugt eine Bestätigung, gebunden an
   Bildhash, Maskenhash und Arbeitsbildrevision. Ohne passende Bestätigung
   werden Farbkorrektur, GPU-Auftrag, ZIP-Export und Ergebnisimport gesperrt.
   Eine Änderung der Maske oder des Arbeitsbildes macht die Bestätigung ungültig.
6. Im neuen JSON-/Qwen-Testweg gilt die Prüfung zusätzlich für erzeugte Flächen
   und Iris-/Hautmasken. Der getrennte manuelle Testweg bleibt weiterhin nutzbar.

Es gibt keine Sonderregel `if image == 05555`. Bildnummern kommen nur im
Vergleichslauf vor. Ein Benutzer kann einen falschen Vorschlag bewusst
bestätigen; die Software ersetzt keine Sichtprüfung.

## Tatsächlicher CPU-Vergleich

Geprüft mit den vorhandenen Gewichten, zehn Bild-/Bereichsfällen und unverändertem
Kandidatenschwellwert. Originale wurden nicht verändert. Die Masken wurden
zusätzlich visuell mit den Bildern verglichen. Dies ist keine Ground-Truth-IoU
und keine belastbare allgemeine Erkennungsquote.

| Fall | Beobachtung | Verhalten |
|---|---|---|
| `05555`, Bart, negativ | falsche Maske, Score 0,4048, 108.721 Pixel | unsicher; ungeprüfter GPU-Auftrag gesperrt |
| `05333`, Schnurrbart, positiv | Score 0,8330, 18.275 Pixel | brauchbare Kontur; nach Prüfung exportierbar |
| `05992`, Vollbart, positiv | Score 0,8792, 125.607 Pixel | brauchbare Kontur; nach Prüfung exportierbar |
| `05988`, kurzer Bart, positiv | Score 0,7520, 92.523 Pixel | erhalten; nach Prüfung exportierbar |
| `05797`, Bart, negativ | YOLO hielt Kopfhaare für Bart, Score 0,6101 | anatomische Lageprüfung weist diesen Kandidaten ab |
| `05102`, Haare, positiv | 101.640 Pixel, mittlere Wahrscheinlichkeit 0,9509 | Vorschlag vorhanden; Stirnband wird teilweise mit erfasst, Korrektur nötig |
| `05002`, Haare, positiv | 163.719 Pixel, mittlere Wahrscheinlichkeit 0,9841 | brauchbarer Haarvorschlag; Prüfung bleibt erforderlich |
| `05797`, Haare | FaRL-Gesichtsdetektor nicht eindeutig | sicherer Abbruch statt Kombination mehrerer Gesichter; manuell maskieren |
| `05757`, weitgehend kahl | nur 914 Pixel Haarvorschlag | unsicher; kein stilles Aufblasen zu einer Frisur |
| `05555`, Haare durch Hut verdeckt | leere Haarmaske | abgewiesen; Hut wird nicht als Ersatzhaarfläche verwendet |

Für jede vorhandene Kandidatenmaske versucht der Vergleichslauf zusätzlich
einen echten lokalen Inpainting-Auftrag gegen einen nicht ausführenden
GPU-Prüfadapter. Ohne Maskenprüfung muss er vor dem GPU-Aufruf blockieren.
Bei positiven Bildern wird nach ausdrücklicher Prüfung ein echtes, hashgebundenes
Testpaket erstellt. Kein Diffusionsmodell wird für diese Prüfung aufgerufen.

Der falsche Bart auf `05555` wird vom YOLO-Modell weiterhin vorhergesagt.
**Abgesichert ist seine Verwendung.** Das muss auch im Poster so dargestellt
werden. Ein besser trainierter visueller Klassifikator bleibt möglicher späterer
Zusatzumfang; eine einzelne Konfidenzschwelle behebt das Problem nicht zuverlässig.

## Ohne Qwen wiederholen

```powershell
.venv/Scripts/python.exe -m src.appearance.check_detection
.venv/Scripts/python.exe -m unittest tests.test_detection_review tests.test_beard_segmentation tests.test_segmentation
```

Der Vergleich schreibt `report.json`, Graustufenmasken und `comparison.png` nach
`.cache/detection_check/`. Der Bericht enthält die tatsächlichen Scores,
Bildhashes sowie `unreviewed_blocked` und bei positiven Fällen `confirmed_export`.

Browser: Server neu starten, `Strg+F5`, `http://127.0.0.1:8766`. Bereich auswählen,
Maske bestimmen. Bei `05555` den falschen Bartvorschlag **nicht bestätigen**;
Farbe, Export und GPU-Start bleiben gesperrt. Danach `05333` und `05992` prüfen,
gültige Fläche bestätigen und optional exportieren bzw. auf GPU bearbeiten.
Ein Pinselstrich muss die Bestätigung wieder aufheben.

## Grenzen

Licht, Verdeckung, Kopfhaltung, kleine Gesichter, Stirnbänder und ähnliche
Texturen bleiben schwierig. Auch hohe Scores können falsch sein. Die Lageprüfung
ist großzügig, ersetzt aber keine Qualitätsmessung an einem größeren annotierten
Datensatz. Ein echter sehr ungewöhnlicher Bart kann eine manuelle Maske benötigen.
Die Festlegung für Sonntag steht in [PROTOTYPE_BIS_SONNTAG.md](../../docs/PROTOTYPE_BIS_SONNTAG.md).
