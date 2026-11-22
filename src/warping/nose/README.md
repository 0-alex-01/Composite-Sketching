# Nase: lokales geometrisches Warping

Im Projektordner starten:

```powershell
.venv/Scripts/python.exe -m src.warping.nose.editor --image data/segmentation_test/05333.png --select --preview
```

Einmal elf Punkte setzen, geführt durch die Fenstertitel. Links/rechts sind
ausdrücklich **Bildseiten**:

1. Nasenwurzel oben, Mitte.
2. Linker Rand des Nasenrückens.
3. Rechter Rand des Nasenrückens, ungefähr auf Höhe von Punkt 2.
4. Linker Rand der Nasenspitze.
5. Mitte der Nasenspitze.
6. Rechter Rand der Nasenspitze.
7. Äußerster linker Nasenflügel.
8. Äußerster rechter Nasenflügel.
9. Mitte des linken sichtbaren Nasenlochs.
10. Mitte des rechten sichtbaren Nasenlochs.
11. Nasenunterkante in der Mitte, unterhalb der Spitze.

Nur tatsächlich sichtbare Strukturen markieren. Die Umrisspunkte dürfen sich
nicht kreuzen. Bei Profilaufnahmen, Verdeckung oder starken Perspektiven passt
dieses frontale 2D-Schema möglicherweise nicht.

In der Vorschau: unverändertes Original, Kontrollgeometrie und unverdecktes
Ergebnis. Regler werden nach kurzer Pause oder beim Loslassen berechnet.
**Übernehmen** speichert; Fenster schließen bricht ohne Speicherung ab.

| Regler / CLI | Wirkung |
| --- | --- |
| `--width 0.85` | Gesamte Nase schmaler. |
| `--height 0.9` | Vertikale Länge kürzer, von der Nasenwurzel aus. |
| `--bridge-width 0.8` | Nasenrücken schmaler. |
| `--alar-width 0.8` | Nasenflügel näher zur Mitte. |
| `--tip-width 0.8` | Markierte Spitzenränder näher zur Spitzenmitte. |
| `--tip-lift 0.08` | Spitze im Bild um 8% der ursprünglichen Nasenhöhe anheben. |
| `--nostril-spacing 0.85` | Nasenlochzentren näher zusammen; keine separate Lochdurchmesser-Steuerung. |
| `--nostril-lift 0.05` | Nasenlochzentren im Bild anheben. |
| `--tilt-deg 5` | 2D-Drehung, positiv im Bild im Uhrzeigersinn. |
| `--shift-x 5`, `--shift-y -5` | Verschiebung in Originalbildpixeln. |

Breiten-/Längenwerte sind Faktoren: 1 = unverändert. Lift-Werte sind Anteile der
ursprünglichen Nasenhöhe, positiv nach oben. Faktoren kombinieren sich.
„Spitze anheben“ ist eine Bildverformung, keine Änderung der 3D-Nasenprojektion.

Ergebnisse: `data/warping/nose_edits/<Zeitstempel>/<Bildname>/`.
Die dortige `edit.json` mit demselben Original wiederverwenden:

```powershell
.venv/Scripts/python.exe -m src.warping.nose.editor --image data/segmentation_test/05333.png --edit PFAD/ZUR/edit.json --width 0.85 --preview
```

Vergleichsgalerie ohne erneute Markierungen:

```powershell
.venv/Scripts/python.exe -m src.warping.nose.editor --image data/segmentation_test/05333.png --edit PFAD/ZUR/edit.json --compare-presets neutral narrower wider shorter longer tip-up tip-down narrow-bridge narrow-wings
```

Galerien starten jede Variante neutral plus Preset. `--preset` setzt ebenfalls
die Ausgangsparameter neu; zusätzliche Einzelparameter überschreiben es.
Details zu Rezepten, Begrenzungen und Nachbarregionen: [gemeinsame Anleitung](../README.md).

## Zusätzliche manuelle Regler

`left_alar_width` und `right_alar_width` skalieren den Abstand der jeweiligen
Flügel-/Nasenlochpunkte zur Nasenmitte unabhängig (0.8–1.2, neutral 1).
`left_alar_lift` und `right_alar_lift` heben diese Punkte unabhängig an
(−0.06 bis 0.06 der ursprünglichen Nasenhöhe, neutral 0).
`tip_shift` verschiebt die drei Spitzenpunkte seitlich
(−0.08 bis 0.08 der ursprünglichen Nasenbreite, positiv nach rechts, neutral 0).
Links/rechts meint hier immer die Bildseite. Keine zusätzlichen Klicks nötig.
CLI-Flags verwenden Bindestriche, zum Beispiel `--left-alar-width 1.1`.
Originalbild und absolute Bild-/JSON-Pfade werden nun immer gespeichert/ausgegeben.
