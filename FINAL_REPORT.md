# Abschlussbericht – Composite-Sketching

## Ergänzungsrunde nach erneutem Masterprompt-Abgleich

Der Folgeauftrag ergänzt die zuvor offenen Implementierungen; die endgültigen Colab-/GPU-Läufe übernimmt der Nutzer. Der vollständige Anforderungsabgleich steht in [MASTERPROMPT_CHECKLIST.md](MASTERPROMPT_CHECKLIST.md), der einfachste Einstieg in [COLAB_START_HERE.md](COLAB_START_HERE.md).

Neu implementiert sind eigenständige 2D-Kieferangularität, Kinnrundheit/-spitzheit, Wangenknochendefinition und Stirnhöhe am segmentierten Haaransatz. Sie sind durchgängig in Vertrag, Prompt, Validierung, Werkzeugen, Browser und Kontur-Evaluation vorhanden. Begrenzte Frisuränderungen (kurz/lang/glatt/lockig/wellig) verwenden den vorhandenen 3/5-Seed-Prozess und eine explizit geprüfte Haarmaske. Mehrteilige Qwen-Anfragen werden vollständig validiert, bevor der erste Teil ausgeführt wird.

`notebooks/final_workflow_colab.ipynb` startet die echte Browseroberfläche direkt in Colab. Quellcode und statische Assets sind enthalten. Der private Kernelproxy ersetzt für diesen Weg separate Tunnel und lokale Modellinstallation. Eine exklusive Modellverwaltung gibt Retrieval, Qwen und SDXL jeweils vor dem nächsten großen Modell frei. Der Modellcache ist unabhängig vom Daten-/Ergebniscache konfigurierbar. Qwen 1.5B/4B/14B sind mit festgehaltenen Revisionen und Hardwarevorprüfung auswählbar.

Neue optionale Importsignale prüfen Handüberlappung und FACER-Sichtbarkeit; Blendshapes ergänzen die Ausdruckspräferenz. Beliebige Objekte, Masken und Sonnenbrillen bleiben ausdrücklich unzuverlässig beurteilt. Die Retrievalmatrix samt getrennten modernen/Legacy-Notebooks, Qwen-Vergleich, neuen Konturversuchen, vier interaktiven Dialogfolgen und Referenzkandidatenexport sind ausführbar vorbereitet. Historische 62 Sprachfälle bleiben erhalten; ein separater 74-Fälle-Satz bildet den erweiterten Vertrag ab. Daraus werden noch keine neuen Modellqualitätswerte berichtet.

**Git ist jetzt erledigt:** Branch `feature/final-prototype-integration` angelegt; erster lokaler Integrationscommit `67b8bfe` mit 74 Dateien und rund 4.700 neuen Zeilen. Ergänzungscommit `f21c57f` enthält 60 geänderte/neue Dateien mit rund 3.500 weiteren Zeilen. Ein separater Dokumentationscommit hält die Übergabe fest. Kein Push. Eigene Änderungen wurden gezielt vorgemerkt; private Nutzerdateien, Bilder, Gewichte und Ergebnis-Caches bleiben außerhalb der Commits.

**Lokale Ergänzungsprüfung: 350 Tests erfolgreich**, Rückgabecode 0. Neue Schutz-/Konturregeln, Frisurmasken, Modellfreigabe, Proxyzugriff und Cachekonsistenz sind dabei geprüft. Zusätzlich JavaScript-Syntax und Python-Kompilation erfolgreich. Log: `.cache/final-review/tests-final.log`, Laufzusammenfassung: `.cache/final-review/tests-final.json`. Dies ist keine neue GPU-/Modellqualitätsmessung. Im Zwischenlauf gab es veraltete Notebook-Snapshots und eine überschreibende Rückfrage; beide Ursachen wurden korrigiert.

## Ergebnis und Einstieg

**Der lokale Kern ist vorführbar. Die vollständige Abnahme mit echter semantischer Suche und echter Diffusion bleibt offen.** Fehlende Gewichte und freie Ressourcen wurden nicht durch simulierte Modellergebnisse ersetzt. Die entsprechenden Integrationen und Colab-Notebooks sind vorbereitet.

```powershell
.venv/Scripts/python.exe -m src.integrated_prototype
```

Vorhandener Datenroot: **`../data/05000/`**, 1.000 PNGs einschließlich 05026. `daten/` existierte nicht. Neue Teilordner zum selben Root `../data/` hinzufügen und genau diesen Import wiederholen:

```powershell
.venv/Scripts/python.exe -m src.data_pipeline prepare --root "../data" --output .cache/ffhq
```

Bei vorhandenen passenden Gewichten und ausreichendem RAM danach:

```powershell
.venv/Scripts/python.exe -m src.data_pipeline embed --prepared .cache/ffhq --output .cache/ffhq-index --model siglip2 --batch-size 4
```

Dieser Befehl lädt standardmäßig nichts herunter. Heute meldet er die fehlenden Text-Bild-Gewichte kontrolliert. Installation, alternative Datenroots und sämtliche Bedienbefehle: [QUICKSTART.md](QUICKSTART.md).

## 1. Implementierung

Das vorhandene Studio verbindet jetzt Startbildsuche/ausdrücklich manuelle Galerie, fünf Kandidaten, weitere Ergebnisse, Auswahl des vollständigen Originals, Upload, deutschen Änderungsdialog, gemeinsame Bildhistorie, Undo/Redo, Differenz und PNG-/ZIP-Export.

Neu hinzugekommen sind inkrementelle Qualitätsprüfung und Vektorspeicherung, HF-Adapter, authentifizierter Colab-Suchdienst mit lokaler ID-/SHA-Prüfung, begrenzte lokale deutsche Steuerung, validierte mehrteilige Grundwünsche, gemeinsame Lippenfülle, Kiefer-/Wangen-/Kinn-Grundoperationen, komponierte Geometriefelder sowie drei/fünf bestätigungspflichtige generative Kandidaten. Masken/Revisionen/Batch-IDs verhindern veraltete Übernahmen. Nur eine ausgewählte Variante erzeugt einen Undo-Schritt. Fehler verändern den bestätigten Bildstand nicht.

Daten und große Gewichte werden nicht in Git aufgenommen. Originalbilder wurden weder verschoben noch überschrieben. Volle Landmarken bleiben im SQLite-Cache; das kompakte Manifest enthält Qualitätswerte und normierte Gesichtsverhältnisse.

## 2. Gefundene Fehler und Korrekturen

- Zu steiler Lippenschutz begrenzte Nasenkürzung massiv; gerichteten Übergang und Diagnose ergänzt.
- Suche und Kandidatenwahl waren vom Studio getrennt; gemeinsamer Ablauf hergestellt.
- Vollständiger Datensatzfingerprint führte zu umfassendem Neuaufbau; neuer produktiver Vektorspeicher arbeitet pro Bildinhalt und Modellidentität.
- FaRL lud zunächst unnötig CLIP-Basisgewichte; direkte Konstruktion aus dem FaRL-Checkpoint ergänzt.
- `AutoProcessor` versuchte trotz Offline-Parameter HEAD-Anfragen; lokale Snapshot-Auflösung verhindert dies nun vor Prozessorstart.
- Neue Regler veränderten zunächst den eingefrorenen historischen Benchmark. `semantic-v1` wieder auf seinen bisherigen Katalog begrenzt; der alte Prompt-Hash stimmt exakt: `203dd0cc10dc4e886f7077f8986961cc9cd536322e7d3747a5beaa8059616e16`.
- Veraltete integrierte Notebook-Snapshots neu erzeugt. Historische Notebook-Ausgaben erhalten; deren Test prüft Syntax/Struktur statt Löschung der Ergebnisse zu verlangen.
- Unzuverlässig übersetzbare Teilregion-/Seitenwünsche werden lokal geklärt und nicht still auf einen ganzen Bereich ausgeweitet.

## 3. Tatsächliche Ursache der Warping-Begrenzung

Der frühe normale Browserlauf auf **05026.png** reproduzierte **24 %** bei leichter Kürzung. Das generische RBF-Rückwärtsfeld wurde am Lippenschutz innerhalb von nur **vier Pixeln** auf null gedrückt. Die steile Ableitung verletzte die Schranken der inversen Streckung; die Sicherheitssuche reduzierte die gesamte Nasenbewegung. Starke Kürzung konnte unter die Zehn-Prozent-Grenze fallen.

Es wurde kein belegter Vorzeichen-/Forward-/Backward-Fehler gefunden. Zielpunkte sind Abtastpositionen, `Quelle − Ziel` ist die inverse Verschiebung. Jacobian-, Streckungs- und Bildgrenzprüfungen bleiben aktiv.

Die reine Nasenlänge erhält jetzt einen kontinuierlichen kubischen Übergang zwischen Nasenwurzel, bewegter Nasenbasis und fixierter Oberlippe. Kürzung bewegt sich von der Lippe weg; Verlängerung auf sie zu. Ihre tatsächlich erreichbaren Stärken unterscheiden sich entsprechend.

| Kürzung auf 05026 | Angewandter Anteil der angeforderten Griffbewegung | Erneut erkannte Nasenhöhe relativ zum Original |
|---|---:|---:|
| leicht | 100 % | ca. 0,987 |
| mittel | 100 % | ca. 0,976 |
| stark | 86,9 % | ca. 0,971 |

Die aktuelle Suche verwendet Raster 4 und prüft das Ergebnis vollständig. Die kontrollierte alte Raster-4-Ablation ergibt ca. 21,7 % / 10,8 % / blockiert; sie ist deshalb nicht zahlenidentisch mit der frühen ursprünglichen Raster-1-Oberfläche. Auf den beiden anderen vorläufigen Testgesichtern erreichten die drei Kürzungsstufen jeweils 100 % der angeforderten Griffbewegung.

**Griffziele sind keine unabhängig gemessene anatomische Veränderung.** Die erneute MediaPipe-Erkennung im Ergebnis fällt geringer aus und ist selbst verrauscht. Verlängerung bleibt sinnvoll begrenzt; nominal verschiedene Stufen können dort dieselbe geometrische Grenze erreichen.

## 4. Lippenschutz

Nasenoperationen fixieren die erkannte äußere Lippenkontur. Generische Felder erhalten weichere, abstandsabhängige Übergänge; die reine Nasenlänge nutzt den gerichteten Brückenpfad. Lippenoperationen schützen zusätzlich die erkannte Nase. Gesichtskonturänderungen schützen zentrale Merkmale mit weicheren Übergängen.

In **24 aktuellen Nasenversuchen auf drei echten Bildern** wurden innerhalb der jeweiligen Lippenschutzpolygone **null Pixel verändert**. Das beweist den Pixelschutz dieser erkannten Polygone, keine perfekte anatomische Erkennung.

## 5. Interpolationsfehler und Zustand

Rückwärtsabbildungen werden funktional komponiert: `F_neu(x) = F_alt(G_neu(x))`. Eine einfache Addition wird nicht verwendet. Koordinaten werden interpoliert, die Textur wird vom jeweiligen Referenzbild abgetastet. Farbe und bestätigte generative Änderungen beginnen eine neue Referenz. Undo/Redo stellt Bild und zugehörige Geometrie wieder her; Landmarkencaches sind an Bildinhalte gebunden.

Bei zehn synthetischen Verschiebungen à 0,2 px: wiederholt resampelt MAE **34,44**, komponiert **0,00** gegenüber einmaliger Gesamtabtastung im beschnittenen Innenbereich (RGB 0–255). Auch 1/5/20 Schritte sind gespeichert. Das ist ein synthetischer Texturversuch, kein allgemeiner fotografischer Qualitätswert.

## 6. Embedding-Modell

Vorläufiger Kandidat: **SigLIP2 base/224** für direkte deutsche Texte; **CLIP ViT-B/32** als Baseline. Dies ist eine begründete Integrationsentscheidung, **keine gemessene Modellrangfolge**. Vorhandene CLIP-/FaRL-/FLIP-/ITM-Vergleiche bleiben erhalten. Segmentierungs- oder Face-Recognition-Vektoren ersetzen keinen Text-Bild-Encoder.

Verwendet werden offizielle Vorverarbeitung, SigLIP2-max-length-Padding und L2-normalisierte Cosine-Suche. Modellrevision, Tokenizer und Vorverarbeitungsstand trennen die Indizes. Neue/geänderte Bilder werden einzeln ergänzt. Korrekte Wiederverwendung ist mit einem ausdrücklich gekennzeichneten Testencoder geprüft; **echte neuronale Embeddings wurden mangels Gewichten nicht berechnet**. Geometrisches Re-Ranking ist nur als explizites exploratives Werkzeug vorbereitet.

## 7. Qwen-Konfiguration

Empfehlung für den vollständigen Sprachdialog bleibt **Qwen3-14B**, Revision `40c069824f4251a91eefaf281ebe4c544efd3e18`, NF4 4 Bit mit FP16-Rechnung in Colab. Der aktuelle Vertrag heißt `face-actions-v1.3`. Eine neue Modellmessung dieses erweiterten Vertrags steht aus.

Die vorhandenen Qwen2.5-1.5B-/Qwen3-4B-GGUFs wurden per SHA geprüft. Neue Inferenz wurde bei etwa 1 GB freiem RAM abgewiesen. Die lokale Regelsteuerung ist eine begrenzte Bedienmöglichkeit und wird separat bewertet, nicht als Qwen-Leistung ausgegeben. Historische Modellzahlen stammen aus ihren ausdrücklich benannten früheren Vertragsständen.

## 8. Methoden und Fähigkeiten

| Merkmal | Tatsächliche Methode/Fähigkeit |
|---|---|
| Nase, Augen, Brauen, Mund/Lippen | Lokales Warping; gemeinsame Lippenfülle ergänzt |
| Kiefer | 2D-Breite sowie eigenständige kantigere/weichere Kontur; keine echte 3D-Knochenrekonstruktion |
| Wangen | 2D-Breite und Wangenknochendefinition; keine neu erzeugte Beleuchtung |
| Kinn | Breite/Länge sowie 2D-Rundheit/Spitzheit |
| Stirn | Segmentierungsabhängige Breite und Höhe am tatsächlichen Haar-/Hautübergang |
| Ohren | Vorhandene Größen-/Breiten-/Längen-/Positions-/Abstandskontrollen, nur sichtbare segmentierte Konturen |
| Farbe/Helligkeit | Vorhandene lokale maskierte Farbanpassung für Haar/Bart/Iris/Haut |
| Bart hinzufügen/entfernen | SDXL-Inpainting mit 3/5 Kandidaten und expliziter Übernahme |
| Frisuren | Fünf begrenzte Hauptdialog-Stile, generativ mit geprüfter Haarunterstützung und 3/5 Varianten |
| Brillen/freie neue Inhalte | Vorhandene experimentelle/manuelle Integrationen; kein beliebiger Hauptdialog |

MaskGAN nutzt korrekt Ziel-Labels, Quell-Labels und Quell-RGB; lokale Begrenzung ist nachträgliches Compositing. Die verwendete Architektur hat keinen Rauscheingang: verschiedene Seeds sind dort keine belastbare Stilsteuerung. FLUX Fill nutzt eine Bearbeitungsmaske; Kontext ist eine globale bildkonditionierte Bearbeitung ohne entsprechende harte Maskengarantie. SDXL-Seed und Parameter werden pro Kandidat weitergegeben; echte Diffusionsdiversität ist noch zu messen.

## 9. Mit echten Bildern und Modellen getestet

- Alle 1.000 FFHQ-Bilder mit echtem MediaPipe-Modell geprüft: **253 accepted, 741 review, 6 rejected**. Unsichere Fälle betreffen häufig Mundöffnung/Pose; die sechs Ausschlüsse sind mehrfach erkannte Gesichter.
- Finaler unveränderter Vollimport: **0 Filterungen, 1.000 Cache-Treffer**, Kernlaufzeit ca. **1,06 s**, ohne Export/Kontaktbögen.
- Limit 8 → Limit 12: nur vier neue Bilder geprüft, acht wiederverwendet.
- Zwei reale Testkopie-Teilmengen: zuerst vier Bilder; danach vier hinzugefügt und ein Pixel einer Testkopie geändert → fünf Filterungen, drei Treffer. Dritter Lauf → null Filterungen, acht Treffer. Quell-SHA unverändert.
- **24 aktuelle Nasenversuche**, neun alte Kontrollversuche und **18 geometrische Studio-Vergleiche** auf drei vorläufigen Bildern.
- Echter Edge-Browser: Galerie/Auswahl, Nase/Lippen/Kiefer nacheinander, Differenz, Undo/Redo, PNG/ZIP, Desktop/Mobil. Auf 05026 zusätzlich **Nase kürzer → Nase breiter → Lippen voller**, Undo/Redo per deutschem Text. Keine JavaScript-Fehler oder horizontaler Überlauf.
- Sequenzmessung auf 05026: bei allen drei Schritten null Änderungen außerhalb des jeweiligen inkrementellen Feldes.

Die 3-/5-Kandidatenwahl wurde im echten Browser mit einem **Testadapter** geprüft: Verwerfen, genau eine Übernahme, ein Undo-Schritt, Redo pixelidentisch, danach Geometrie. Das ist keine echte Diffusion.

## 10–11. Testerfolg und gefundene Testfehler

**350 Tests im aktuellen Stand erfolgreich; zuvor 341 im ersten Integrationslauf.** Anfangs: 324 Tests und drei Notebook-Artefaktfehler. Ein Zwischenlauf nach Katalogerweiterung hatte acht Benchmark-Integritätsfehler; Ursache behoben, historische Rohberichte unverändert. Im aktuellen finalen lokalen Lauf keine verbleibenden Testfehler. Erwartete Fehler-/Konfliktmeldungen negativer Tests im Log sind kein fehlgeschlagener Gesamtlauf.

Logs: `.cache/baseline-tests.log`, `.cache/final-validation/full-tests-final.log`, `browser/report.json`, `variants-browser/report.json`. Die Tests prüfen Verarbeitung, Verträge und Regressionen; sie ersetzen keine echte Modell- oder Menschenbewertung.

## 12. Ressourcenbedingte offene Prüfungen

Hardware: **Intel Core i3-1115G4, 2 Kerne/4 Threads, 8 GB RAM**, Python 3.12.13, Torch 2.14.1+cpu, kein CUDA-Backend. Physischer Grafiktyp/VRAM konnten wegen verweigerter CIM-Abfragen nicht belastbar bestimmt werden.

Offen sind echte Text-Bild-Embeddings/Retrievalqualität, neue Qwen-Inferenz, SDXL/FLUX-Inferenz, neue MaskGAN-Ausführung, echte Ohr-/Haar-/Bart-/Stirnsegmentierungsabnahme sowie vollständige GPU-/Tunnel-Browserläufe. MaskGAN- und FACER-Gewichte sind vorhanden, aber bei der aktuellen freien RAM-Menge nicht sicher neu ladbar.

Handüberlappung und FACER-Sichtbarkeit/Haarüberdeckung sind inzwischen optional integriert, aber noch nicht neu mit ihren echten Modellen abgenommen. Objekte, Sonnenbrillen und Masken sind weiterhin nicht ausreichend automatisch abgesichert. Fehlende Messungen werden ausgewiesen; Kontaktbögen/unsichere Fälle benötigen Sichtkontrolle. Eine nach Erscheinungsgruppen annotierte Fairnessstudie liegt nicht vor. Der aktive Verlauf liegt im Prozess; vor Serverneustart ZIP exportieren.

Alle Modellgrößen, Pfade, Prüfsummen und Primärquellen: [MODEL_INVENTORY.md](evaluation/reports/MODEL_INVENTORY.md). Es gab keine großen automatischen Gewichtedownloads, keine Kopien großer Gewichte, keinen Push, keine bezahlten API-Aufrufe und keine Veröffentlichung von Bildern.

## 13–14. Wissenschaftliche Ergebnisse und Poster

62 Sprachfälle mit Sollwerten und Aufteilung 40 Entwicklung / 22 zunächst zurückgehalten: erste Regelmessung 58/62; nach allgemeinen Korrekturen 60/62 auf inzwischen bekannten Fällen. Beide Ergebnisse bleiben gespeichert. Die spätere Zahl ist **kein neuer unabhängiger Testnachweis**. Die beiden verbleibenden Unterschiede betreffen Rückfragegründe; dabei wird kein Bild bearbeitet.

Historischer `semantic-v1`-Vergleich: 5/20 (Qwen2.5-1.5B), 12/20 (Qwen3-4B), 18/20 (Qwen3-14B). Separater `face-actions-v1.1`-Bericht: 19/20; alle 20 Rohantworten erneut gegen die Sollwerte geprüft. Verschiedene Aufgaben-/Promptstände und neue Regeln werden nicht zu einer gemeinsamen Modellrangfolge vermischt. Die Angaben 60 passende W-Aufträge/12 S-Aufträge konnten hier nicht als neue kontrollierte Messung nachgewiesen werden.

Es gibt keine neuen Bildqualitätswerte für MaskGAN/SDXL/FLUX und keine Rankingmetriken ohne Relevanzurteile. Referenzfallstudien mit ausgeschlossener Zielperson sind implementiert, noch nicht vollständig durchgeführt. Empfohlen fürs Poster: Nasendiagnose, synthetischer Interpolationsvergleich, reale Dialogbildfolge und ehrlich beschriftete Methodenübersicht. PNG/PDF-Dateien und Einordnung: [POSTER_RESULTS.md](evaluation/reports/POSTER_RESULTS.md).

## 15. Konkrete nächste Schritte

1. Neue FFHQ-Teilordner zum selben tatsächlichen Root hinzufügen und Import oben wiederholen. Kontaktbögen prüfen, bei Bedarf `overrides.csv` pflegen.
2. `notebooks/ffhq_incremental_colab.ipynb` in passender Laufzeit ausführen, private Daten-/Cachepfade einstellen, Gewichte bewusst provisionieren und optional Suchdienst verbinden.
3. Qwen-/SDXL-Dienstnotebooks mit dem neuen Quellstand neu starten; bei knappen Ressourcen getrennte geeignete Laufzeiten verwenden. Echten gesamten GPU-Browserlauf nachholen.
4. Drei/fünf echte SDXL-Seeds samt Diversität, Auswahl/Verwerfen und nachfolgender Geometrie visuell abnehmen. Segmentierungen auf geeigneter Hardware prüfen.
5. Drei eigene Evaluationsbilder in `evaluation/config.json` eintragen. Neue Qwen-, Retrieval- und Methodenvergleiche, manuelle Bewertungen und Referenzfälle ausführen. Präzision/nDCG bleiben bis dahin offen.
6. Neue 2D-Konturregler und die fünf begrenzten Frisurtypen visuell abnehmen. Echte 3D-Struktur, unsichtbare Ohrrekonstruktion und beliebige Frisuren werden nicht versprochen.

```powershell
.venv/Scripts/python.exe evaluation/scripts/geometry_evaluation.py
.venv/Scripts/python.exe evaluation/scripts/method_comparison.py
.venv/Scripts/python.exe evaluation/scripts/language_evaluation.py --backend rules
.venv/Scripts/python.exe evaluation/scripts/sequence_evaluation.py
.venv/Scripts/python.exe -m src.runtime_audit --verify-checksums
.venv/Scripts/python.exe -m unittest discover -s tests -q
```

Bewertungsregeln: [MANUAL_REVIEW.md](evaluation/MANUAL_REVIEW.md). Architektur: [FINAL_ARCHITECTURE.md](docs/FINAL_ARCHITECTURE.md).

**Früherer Git-Blocker behoben:** Der erste Lauf konnte `.git/refs` nicht beschreiben. Mit dem ausdrücklichen Folgeauftrag wurde der Integrationsbranch erfolgreich angelegt und lokal committet. Ursprüngliche Nutzer-ZIPs/JSONs/`external/` und Forschungsergebnisse wurden bewahrt. Bilder, Gewichte und Caches werden weiterhin nicht committet.

## Abnahmetabelle

| Funktion | Implementierung | Teststatus | Einschränkungen |
|---|---|---|---|
| FFHQ-Import | fertig, inkrementell; neue optionale Verdeckungssignale | echte 1.000 Bilder mit früherer Filterversion; neue Überlappungsregeln synthetisch geprüft | neue optionale Modellabnahme offen |
| Fingerprints/Duplikate/Overrides/Wiederaufnahme | fertig | automatisiert; reale Quell-SHA geprüft | Standardcache prüft unveränderte Stat-Daten zuerst |
| Inkrementelle Embeddings | fertig für neue HF-Adapter | Testencoder-Verträge geprüft | echte Gewichte fehlen |
| Deutsche semantische Suche | lokal/Colab integriert | lokale Dienstverträge geprüft | echte Qualität/Colab offen |
| Fünf Startbilder/Auswahl | fertig | echter Browser mit FFHQ | reale manuelle Galerie; Ranking offen |
| Deutsche Grundsteuerung | fertig, begrenzt | 62 definierte Fälle | kein allgemeines Qwen-Verständnis |
| Qwen | integriert, v1.3, drei Profile, Mehrteiligkeit | historische Rohantworten geprüft | neue v1.3-Inferenz offen |
| Nasenkürzung/Lippenschutz | verbessert | echte drei Gesichter, Diagnose, 24 aktuelle Versuche | abhängig von erkannten Konturen/Spielraum |
| Sequenzielle Geometrie | komponierte Rückwärtsfelder | echte Dialogfolgen; synthetisch 1/5/10/20 Schritte | lange fotografische Reihen offen |
| Kiefer/Wangen/Kinn | Breiten/Länge, Angularität, Rundheit/Spitzheit, Wangenknochendefinition integriert | frühere echte Kieferfolge, neue synthetische Kontur-/Schutzprüfungen | 2D-Grenzen; neue fotografische Abnahme offen |
| Ohren/Stirn | Ohrregler und segmentierte Stirnbreite/-höhe integriert | Verträge/synthetische Tests | neue echte Segmentierungsabnahme offen |
| Farbe | vorhandene Pipeline erhalten | echte Rechenoperation mit Testmasken | neue fotografische Maskenstudie offen |
| 3/5 Varianten | integriert | Session-/UI-Test mit Testadapter | keine echte Diffusion |
| Begrenzte Frisuren | Hauptdialog und 3/5-Varianten integriert | Auftrags-/Maskenverträge synthetisch geprüft | neue echte SDXL-Abnahme offen |
| Undo/Redo/Fehlerzustand/Export | fertig | echte Browser- und automatische Tests | vor Prozessende ZIP exportieren |
| Evaluation | Skripte/Notebooks/Bögen/Abbildungen vorhanden | lokale Messungen/Notebookintegrität geprüft | GPU-/Relevanz-/Menschen-/Referenzstudien offen |
| Vollständiges Colab-Studio | eigenständiges Notebook, echte HTML-UI, privater Proxy, exklusiver Modellpool | Quellsnapshots/Syntax/Verträge lokal prüfbar | Nutzer führt GPU-/Proxy-Lauf aus |
| Branch/lokale Commits | erstellt | `67b8bfe`, `f21c57f`, separate Dokumentationsübergabe | kein Push |

## Ergänzung vom 13.12.2026: erneute Nutzerdialog-Regressionen

Aktueller Sprachprompt: `face-actions-v1.5`. Die Anwendung verwirft veraltete Rückfragen bei neuen vollständigen Wünschen auch im selben Merkmal, erhält unvollständige Antworten im ursprünglichen Kontext und trennt Farberhalt/koordinierte Substantive nicht mehr blind an „und“. Vollständige neue Wünsche erhalten keinen unnötigen vorigen Auftrag als Anker. Amorbogen, offene Augen, relative Haarhelligkeit und deklarative Frisurwünsche sind im Prompt präzisiert. Widersprüche dürfen einen erneuten Modellversuch auslösen; keine regelbasierte Ersetzung von Qwens Editentscheidung.

Neuer lokaler 2D-Regler `chin_angularity`: bewegt die beiden Kinnflanken vertikal für eine kantigere/weichere Unterkante; Kieferecken, Kinnbreite und Kinnspitze bleiben in den Zielknoten unverändert. Benachbarte Pixel können wegen des glatten Warpfeldes beeinflusst werden. Echte neue fotografische Abnahme bleibt offen. Isolierte Nasenspitzenlänge oder 3D-Abflachung ist weiterhin nicht verfügbar und darf nicht stillschweigend durch Nasenlänge oder Spitzenposition ersetzt werden.

Modellrequest, rohe Ausgaben, tatsächliche Modellmetadaten und Neuinterpretationen werden mit der Sitzung exportiert, auch für abgelehnte Wünsche. 22 zusätzliche bekannte Regressionen im Colab-Modellvergleich bewerten die unbearbeitete Qwen-Ausgabe. Keine neue GPU-Qualitätsmessung wird behauptet; das reale Modellprofil der gemeldeten Sitzung lässt sich aus dem kopierten Dialog allein nicht feststellen.

Abschließende lokale Prüfung: **87 gezielte Tests erfolgreich**. Echter Edge-Browser mit FFHQ und MediaPipe: Nasenflügel, neuer Kinnregler, Amorbogen, Augenbrauenhöhe, Undo/Redo, Differenz, PNG/ZIP und mobile Ansicht erfolgreich; Sprache ausdrücklich durch kontrollierte Antworten ersetzt. Artefakte unter `.cache/dialogue-v15-review/`. Die neue reale Qwen-Semantik und SDXL-Bildqualität sind damit nicht gemessen.

## Ergänzung: paralleler 70.000-Bilder-Import

Filterlauf auf begrenzte persistente CPU-Prozesse, eine einstellbare Warteschlange, einmaliges Lesen im Standardfilter und gebündelte SQLite-Transaktionen umgestellt. Die Qualitätsregeln und Filteridentität bleiben unverändert; vorhandene Entscheidungen werden wiederverwendet. Neue kompakte Datensätze vermeiden Rohlandmarkenlisten. Notebook zeigt Durchsatz, Cachetreffer, vorläufige Review-Zahl und danach die häufigsten Review-Gründe. Keine volle Bildkopie und keine automatische Lockerung für eine höhere Annahmequote.

38 gezielte Tests erfolgreich, einschließlich serieller/paralleler Gleichwertigkeit, begrenzter Parallelität, Abbruch/Wiederaufnahme, Worker-Protokoll und aktueller Notebook-Snapshots. Lokaler Versuch mit echtem MediaPipe vor Modellstart durch RAM-Prüfung blockiert (etwa 0,37 GB frei). Reale Colab-/Drive-Durchsatzmessung offen; 20–50 Bilder/s sind kein nachgewiesenes Ergebnis. Details und aktualisierte Befehle in `COLAB_START_HERE.md` und `PROGRESS.md`.
