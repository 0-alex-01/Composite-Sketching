# Integrationsplan und Bestandsaufnahme

Stand: 10.12.2026, vor Implementierung. Basis: `ece05e8` auf
`feature/experimental-face-lab`; Zielbranch: `feature/integrated-prototype`.
Keine versionierten Änderungen vorhanden; unversionierte Daten/Archive und
`external/` bleiben erhalten. Bestehende Notebooks werden nicht geändert.

## Inventar

| Funktion | Neueste Quelle auf der Basis | Nachweis / Einordnung |
|---|---|---|
| Lokales Warping, 12 Merkmalskataloge | `src/warping`, `src/llm_edit/runner.py` | Bestehende geometrische Tests; sieben automatisch annotierbare Merkmale. Andere benötigen bildgebundene manuelle Rezepte. |
| MediaPipe-Landmarken | `src/landmarks`, `src/appearance/masks.py` | Vorhandene Detektor-/Mappingtests; isolierte Umgebung möglich. Erkennung auf dem aktuellen Bild wiederholen. |
| FACER Haut-/Haarsegmentierung, Iris- und Bartmasken | `src/appearance/masks.py`, `beard.py` | Implementiert und mit Verträgen geprüft; tatsächliche Bildqualität hängt von Bild und Modellen ab. Maskenprüfung beibehalten. |
| CIELAB Farbe / Helligkeit | `src/appearance/colors.py` | Lokale Pixeltests, unveränderte Pixel außerhalb der Maske. |
| SDXL-Inpainting und Überblendung | `src/appearance/inpainting.py`, `packages.py`, `diagnostics.py` | Adaptertests mit Ersatzpipeline sind kein Nachweis echter GPU-Generierungsqualität. Vorhandene lokale und Remote-Ausführung wiederverwenden. |
| Gemeinsame Qwen-Aufträge | `src/face_actions` | Dokumentierter älterer Sprachlauf 13/20; aktuelle Sprachqualität nicht neu gemessen. Ein Auftrag pro Entscheidung; Mehrfachwünsche werden geklärt. |
| Bisheriger Warping-Dialog | `src/llm_edit/dialogue.py`, `src/edit_demo/session.py` | Besitzt Undo und Kontext, aber getrennten Werkzeugvertrag. Kein stiller Austausch mit dem gemeinsamen Qwen-Dienst. |
| Ohren-/Stirnkonturen, Haarverlängerung, Modellvergleich | `src/experimental_lab` | Experimentell, keine automatische Freischaltung im Hauptdialog. |
| MaskGAN, DragGAN/DragDiffusion, FLUX Kontext | jeweilige Module und experimentelle Branches | Keine ausreichende Evidenz für einen stabilen gemeinsamen Ausführungspfad; erhalten, nicht integriert. |

Ausgeführte Ausgangsprüfung: 40 Tests in `test_llm_edit`, `test_appearance`,
`test_face_actions`, `test_appearance_inpainting`, alle erfolgreich. Darunter
kontrollierte Modellantworten und Ersatzpipelines; kein echter Qwen-/SDXL-Lauf.

## Umsetzung

1. Eigenständiges Paket mit gemeinsamem Bildzustand, revisionsgebundenen
   vorbereiteten Aufträgen und vollständigen Undo-/Redo-Snapshots.
2. Bestehenden Validator und Planadapter verwenden. Warping auf aktuellem Bild
   neu annotieren; Farbe und Inpainting auf derselben aktuellen Revision.
3. Notebook als Einstieg; Oberfläche in Python-Modul: Bildpaar, Dialog,
   Transformationen, Maskenprüfung, Export und einklappbare Diagnose.
4. Modelle erst bei Verwendung laden; Anbieter und GPU-Pipeline wiederverwenden.
   Keine automatische Installation oder Gewichtsdownloads beim Notebookstart.
5. Sequenzen, Historie, Fehleratomarität, Maskenbindung und echte geometrische /
   Farbausführung prüfen. Modelltests ausdrücklich getrennt ausweisen.

Bestätigte Ausrichtung: vollständig Google Colab mit GPU, gemeinsames Klären
bei mehreren Änderungen in einem Satz. Das Notebook enthält jetzt ein
deterministisches Quellpaket; Qwen und SDXL werden direkt und erst bei Bedarf
in derselben Laufzeit geladen. Ein echter gemeinsamer GPU-Lauf ist noch offen.

Aktualisierte Nutzervorgabe: eigene helle Oberfläche auf localhost statt
Notebookbedienung. `start_studio.cmd` startet den Browser auf Port 8766.
Das zentrale Notebook dient jetzt ausschließlich als GPU-Dienststarter;
die frühere Colab-Widgetfassung bleibt separat erhalten. Bestehende
Qwen-/SDXL-Transporte werden wiederverwendet. Mehrfachwünsche bleiben bei
Rückfragen. Änderungen sollen auf dem Featurebranch committed werden.
