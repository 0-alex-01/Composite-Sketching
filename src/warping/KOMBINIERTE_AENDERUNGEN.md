# Kombinierte Änderungen: Befunde und Korrekturen

Stand: 21.11.2026. Untersucht wurden die gespeicherten Testläufe mit Bild 05370
(Augenbrauen) und 05988 (Augen), ihren manuellen Landmarken und ihren JSON-Rezepten.
Die alten Läufe bleiben unverändert. Neue Ergebnisse liegen in eigenen Laufordnern.

## Was die schwache Wirkung verursacht hat

1. **Innere Fixpunkte bei überlappenden Einflussflächen.** Jede Braue beziehungsweise
   jedes Auge erhielt vorher einen eigenen stationären Rand. Bei überlappenden
   Einflussflächen lagen Randpunkte einer Seite mitten im bewegten Gewebe der
   anderen Seite. Der Solver musste dort gleichzeitig Bewegung und Stillstand
   über sehr kurze Distanzen erreichen. Die Verzerrungsprüfung schwächte deshalb
   die gemeinsame Änderung stark ab. Einzeln erreichten die Brauen deutlich mehr
   Bewegung als gemeinsam. Das passt zur beobachteten gegenseitigen Blockierung.
2. **Ein gemeinsamer Begrenzungsfaktor.** Bei einer schwierigen Seite wurden bisher
   beide Seiten gleich stark abgeschwächt. Zusätzlich konnte die grobe Suche von
   100 % direkt auf 20 % springen und dort aufhören, obwohl stärkere sichere
   Verformungen dazwischen lagen.
3. **Überlagerte Regler.** Gesamtgröße, Breite und lokale Faktoren multiplizieren
   sich. Das kann gewünschte Effekte verstärken oder ausgleichen. Im Augenrezept
   ergeben beispielsweise `opening ≈ 0.519` und `upper_lid ≈ 0.575` zusammen
   zunächst nur etwa 0.298 der oberen Öffnung, bevor Kurvenregler hinzukommen.
   Positive Lidhebung bewegt beide Lider nach oben: oben öffnet sie, unten schließt sie.
4. **Irisschutz und fehlende Bildinhalte.** Das Augenrezept verwendet auf beiden
   Seiten `follow`, rechts zusätzlich Irisvergrößerung und Blickverschiebung.
   Diese Vorgaben konkurrieren räumlich mit starker Lidverformung. Größere
   Lidöffnung kann außerdem verdeckte Augenflächen verlangen, die im Bild fehlen.
   Eine freie Verformung macht den Effekt stärker, kann dabei aber Iris und Pupille verzerren.

An den Kontrollpunkten wird eine gemeinsame Zielgeometrie vorgegeben. Es wird
kein unabhängiges Pixel-Ergebnis pro Regler gemittelt. Die Kombination der
Zielgeometrien, ihre festen Nachbarn und die gemeinsame Sicherheitsbegrenzung
erklären hier die beobachtete schwache Wirkung.

## Was geändert wurde

- Automatische stationäre Randpunkte liegen nur noch am äußeren Rand der
  gemeinsamen Einflussfläche. Sie werden entfernt, wenn sie innerhalb einer
  anderen aktiven Einflussfläche liegen. Explizite manuelle Fixpunkte und
  Schutzpolygone bleiben verbindlich.
- Der Einflussbereich berücksichtigt die angeforderte Zielkontur, damit bewegte
  Landmarken möglichst nicht in den auslaufenden Rand geraten. Die Erweiterung
  ist begrenzt; Bildgrenzen und sämtliche Verzerrungsgrenzen bleiben verbindlich.
- Die Stärkensuche verfeinert ihren sicheren Bereich. Danach versucht sie, jede
  Region separat wieder stärker anzuwenden. Jede Erhöhung wird an der gesamten
  kombinierten Verformung auf Originalauflösung geprüft. Es gibt keine Garantie
  für die mathematisch größtmögliche Stärke.
- Brauen werden in ihrer lokalen Achse bearbeitet: Länge entlang der Braue,
  Dicke quer dazu. Die Dicke verschiebt die Mittellinie und den Bogen nicht mehr.
  Die Bogenposition bewegt innere Konturstationen weich statt nur ein Punktpaar.
- Orange zeigt die angeforderte, Magenta die erreichte Kontur. Zielmaße und
  erreichte Maße stehen nebeneinander. Die Stärke erscheint pro Region im Plot,
  im Terminal und in `run.json` unter `region_motion_scales` beziehungsweise
  `effective_geometry.<Region>.motion_scale`.
- `motion_scale` bleibt als kompatible Zusammenfassung die kleinste regionale
  Stärke. Sie ist ein Anteil der Landmarkenbewegung, kein Bildqualitätswert.
  Die neuen Läufe und Rezepte tragen `solver_version: 2`.

## Vergleich mit gespeicherten Tests

| Fall | Bisher | Nach Korrektur | Einordnung |
| --- | --- | --- | --- |
| Brauen 05370 | Beide 20.0 % | Bildlinks 71.0 %, bildrechts 74.6 % | Deutlich sichtbarer Effekt; gleiches Bild, gleiche Landmarken und Zahlenwerte, verbessertes Brauenmodell. |
| Augen 05988, ursprüngliche Iris-/Blickvorgaben | Beide 14.2 % | Beide 15.4 % | Bleibt stark begrenzt; der Schutzkonflikt wird nicht einfach aufgehoben. |
| Augen 05988, zusätzlicher freier Formtest | Kein identischer bisheriger Lauf | Bildlinks 95.8 %, bildrechts 32.7 % | Zusätzlich `iris_mode=free`, `iris_scale=1`, `gaze_x=y=0`; andere Vorgaben, daher kein gleichwertiger Vorher-nachher-Vergleich. |

Die freie Augenvariante zeigt sichtbar eine vertikale Irisdehnung links.
Sie demonstriert die stärkere Formwirkung, ist aber keine anatomisch saubere
Lösung für eine größere Lidöffnung mit unveränderter Iris. Die rechte Seite
bleibt auch ohne Irisschutz durch die starke Konturänderung begrenzt.

Bildvergleiche, jeweils links beginnend mit Original und bisherigem Ergebnis:

- [Brauen: Original, bisheriger und neuer Warp](../../data/warping/runs/Warping-c6b52fd0/eyebrows/20261121T150553_384232Z/original/solver_comparison.png).
- [Augen: Original, bisheriger Warp, neuer Warp mit Irisschutz und freier Formtest](../../data/warping/runs/Warping-c6b52fd0/eyes/20261121T150547_906550Z/original/solver_comparison.png).

Die Bilddateien liegen in den lokal ignorierten Laufordnern und werden nicht
automatisch mit Git weitergegeben. In den gleichen Ordnern liegen `edit.json`,
`run.json`, Original, Ergebnis und Diagnosebilder.

Das Brauenmodell hat nun die Kennung `brow_centerline_v2`. Das Laden eines alten
Brauenrezepts berechnet es mit dem verbesserten Modell neu. Bereits gespeicherte
alte Ergebnisbilder sind der Beleg für die frühere Geometrie; eine pixelgleiche
Wiederholung über verschiedene Solver-/Modellversionen wird nicht zugesichert.

## Nächster manueller Test

Start bleibt `python -m src.warping`. Zum Vergleichen zunächst einen Regler ändern,
danach einen zweiten hinzufügen und Zielkontur, erreichte Kontur und regionale
Stärke beobachten. Dicke und Bogenhöhe der Braue sollten unabhängig steuerbar sein.
Bei Augen Öffnung und Iris-/Blickänderung zunächst getrennt bewerten. Im freien
Modus die Irisform ausdrücklich mitkontrollieren.

Automatisierte Regressionen prüfen überlappende Einflussflächen, getrennte
Stärken, kombinierte Brauenregler, Irisschutz, Neutralstellung, Maskengrenzen,
Vorschau-Callbacks sowie Speichern und Wiederholen. Die Rastergrenzen sind
unverändert: Determinante mindestens 0.35, inverse Streckung zwischen 0.5 und 2.
Eine sichere Rasterabbildung ist weiterhin kein Nachweis anatomischer Plausibilität.
