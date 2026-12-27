# Tatsächliche Ergebnisse für das wissenschaftliche Poster

Stand: Lauf vom 12.12.2026. **Der lokale Bearbeitungskern ist mit echten Bildern geprüft. Ein vollständiger semantischer Retrieval-/Diffusionslauf wurde mangels Gewichten und geeigneter lokaler Ressourcen nicht durchgeführt.**

## Forschungsfrage und Ziel

Kann ein Mensch aus einer deutschen Personenbeschreibung ein Startgesicht auswählen und dessen Merkmale schrittweise kontrolliert verändern, ohne zuvor bestätigte Veränderungen unnötig zu verlieren?

Untersucht werden getrennt: Sprachinterpretation, technische Ausführung, tatsächlich sichtbare Veränderung und Schutz benachbarter Regionen. Ein gültiger JSON-Auftrag ist kein Nachweis für eine passende Bildänderung. Cosine-Similarity ist keine personenübergreifende Qualitätsbewertung.

## Methoden und Versuchsaufbau

- 1.000 vorhandene FFHQ-PNGs unter `../data/05000/`, unveränderte Originale.
- MediaPipe: echte Landmarken, Pose aus Transformationsmatrix, normierte Gesichtsverhältnisse; Schärfe, Belichtung, Augen- und Mundöffnung als zusätzliche Signale.
- Vorläufige Bildauswahl für geometrische Messungen: 05026, 05000, 05002. Keine repräsentativ annotierte Stichprobe.
- 8 Nasenoperationen × 3 Gesichter = 24 aktuelle Warps, zusätzlich 9 Kontrollversuche mit dem alten Vier-Pixel-Lippenschutz. Gemeinsames Suchraster 4; abschließende Sicherheitsprüfung immer in voller Auflösung.
- Zusätzlich 6 geometrische Aufgaben × 3 Bilder = 18 tatsächlich ausgeführte Studio-Warps bei 512×512 für die vorbereitete Methodenmatrix.
- Sequenzielle Browserbearbeitung mit echten Bildern, Undo/Redo, PNG/ZIP, Desktop/Mobil-Screenshots. Generative Auswahl separat mit einem ausdrücklich gekennzeichneten Testadapter geprüft.
- Synthetische Subpixeltextur für den kontrollierten Interpolationsvergleich; diese Abbildung zeigt keine Ergebnisse generativer Modelle.

## Gemessene Befunde

| Versuch | Ergebnis | Einordnung |
|---|---|---|
| Qualitätsprüfung 1.000 Bilder | 253 accepted, 741 review, 6 rejected | Ausschlüsse: mehrfach erkannte Gesichter; unsichere Qualitätsfälle bleiben offen |
| Erneuter unveränderter Vollimport | 1.000 Cache-Treffer, 0 erneute Filterungen | Gemessene Kernlaufzeit 1,06 s; Export/Kontaktbögen nicht in dieser Zeit enthalten |
| Reale kleine Teilmengen | Erst 4 neu; danach 4 hinzugefügt + 1 Testkopie geändert: 5 neu geprüft, 3 Cache-Treffer; danach 0 neu / 8 Cache | Original-SHA der verwendeten Quellen unverändert |
| 05026: neue Nasenkürzung leicht/mittel/stark | 100 % / 100 % / 86,9 % der angeforderten Griffbewegung | Sicherheitsbegrenzung aktiv; keine unabhängige Messung der sichtbaren Nasenlänge |
| 24 aktuelle Nasenversuche | 0 veränderte Pixel innerhalb der jeweiligen Lippenschutzpolygone | Gilt für die erkannten Polygone dieser drei Bilder, keine allgemeine Segmentierungsgarantie |
| 05026: unabhängige erneute Erkennung | Höhenverhältnis ca. 0,987 / 0,976 / 0,971 für die drei Kürzungsstufen | MediaPipe im Ergebnis erneut ausgeführt; verrauschte Schätzung, keine anatomische Ground Truth |
| Synthetisch: 10 × 0,2 px Verschiebung | Wiederholt: MAE 34,44; komponiert: MAE 0,00 gegenüber einmaliger Gesamtabtastung | RGB-Intensitätsskala 0–255, beschnittener Innenbereich, synthetische Zufallstextur |
| Hauptsuite | 341 Tests erfolgreich | Verarbeitung, Verträge und Regressionen; kein Ersatz für Modell-/Menschenbewertung |

Die absolute Größe eines Griffziels darf nicht als tatsächliche visuelle Veränderung ausgegeben werden. Für 05026 liegen bei starker Kürzung ca. 23,23 px angeforderte und 20,18 px skalierte maximale Griffbewegung vor; die erneut erkannten Landmarken verändern sich deutlich weniger. Beide Größen sind deshalb separat gespeichert.

## Ursache der Nasenbegrenzung

Das generische RBF-Rückwärtsfeld wurde am Lippenschutz innerhalb von nur vier Pixeln auf null reduziert. Die dadurch steile lokale Ableitung verletzte die Schranken der inversen Streckung; die Suche reduzierte daraufhin die gesamte Nasenstärke. Der frühe normale Browserlauf reproduzierte 24 % für die leichte Kürzung.

In der kontrollierten Raster-4-Ablation auf 05026 erreichte der alte Schutz etwa 21,7 % / 10,8 %; die starke Kürzung scheiterte an der Zehn-Prozent-Grenze. Diese Zahlen sind wegen des Suchrasters nicht identisch mit der frühen ursprünglichen Raster-1-Oberfläche.

Der neue reine Nasenlängenpfad verbindet die verschobene Nasenbasis mit der fixierten Oberlippe durch einen kontinuierlichen kubischen Übergang. Kürzen und Verlängern erhalten dadurch unterschiedliche tatsächliche Spielräume. Jacobian-, Streckungs- und Bildgrenzen bleiben aktiv. Es wurde kein Schutz blind entfernt und kein Beleg für eine Forward-/Backward-Verwechslung gefunden.

## Sprache: historische und neue Ergebnisse getrennt

Historischer `semantic-v1`-Vergleich, unveränderte 20 Fälle aus vorhandenen Berichten: Qwen2.5-1.5B Q4_K_M 5/20, Qwen3-4B Q4_K_M 12/20, Qwen3-14B NF4 18/20. Ein anderer vorhandener Bericht (`face-actions-v1.1`) enthält 19/20; alle 20 Rohantworten wurden nachgelesen und gegen ihre Sollwerte geprüft. Das sind keine neuen Inferenzläufe und keine direkt austauschbaren Tests.

Neue lokale Regelsteuerung: 62 definierte Fälle, davon 40 Entwicklungsfälle und 22 zunächst zurückgehaltene Fälle. Erste Messung v1: 58/62, darunter 18/22 im zurückgehaltenen Teil. Nach allgemeinen Bedien-/Sicherheitskorrekturen v1.1: 60/62, darunter 20/22 auf denselben inzwischen bekannten Fällen. Die spätere Zahl ist eine Regressionsmessung und kein neuer unabhängiger Generalisierungsnachweis. Beide Berichte bleiben erhalten.

Die beiden verbleibenden Unterschiede betreffen Rückfragegründe bei nicht unterstützten/ungültigen Wünschen; es wird dabei kein Bild bearbeitet. Eine neue Qwen-Messung mit dem erweiterten Vertrag `face-actions-v1.2` ist offen. Die lokalen GGUF-Läufe wurden vor Inferenz wegen freien RAMs von etwa 1 GB abgewiesen.

## Modellvergleich und Retrieval

SigLIP2 ist vorläufiger Kandidat für direkte deutsche Texte, CLIP die vorbereitete Baseline. CLIP, FaRL FaceCLIP, FLIP und FLIP-ITM aus dem vorhandenen Notebook bleiben erhalten. Hier wurde keine neue Rangfolge dieser Modelle gemessen. Keine neuen Top-5-Suchergebnisse und keine Precision-/Hit-Rate-/nDCG-Werte ohne echte Gewichte und unabhängige Relevanzurteile.

MaskGAN ist korrekt als semantisch konditionierter Generator behandelt: Zielmaske, Quellmaske, Quell-RGB. Lokale Begrenzung entsteht durch nachträgliches Compositing. Die verwendete Generatorarchitektur besitzt keinen Rauscheingang; mehrere Seeds sind deshalb keine belastbare Quelle von Stildiversität. Für auswählbare stochastische Inhalte wird im Studio SDXL verwendet. FLUX Fill und Kontext bleiben Vergleichsverfahren. Die Primärquellen sind im [Modellinventar](MODEL_INVENTORY.md) verlinkt.

Die Methodenmatrizen beschriften nicht ausgeführte Verfahren ausdrücklich. Fehlende Modelle oder nicht unterstützte Aufgaben wurden nicht durch simulierte Bilder ersetzt. Es liegen keine neuen Bildqualitätswerte für MaskGAN, SDXL oder FLUX vor.

## Qualitative Sichtprüfung und Limitationen

Die Desktop-/Mobiloberfläche sowie Nasendiagnose und Methodenraster wurden als echte Bilder betrachtet. Die Kürzung ist lokal sichtbar; Lippen bleiben im gemessenen Schutzpolygon unverändert. Das ist eine qualitative Beobachtung ohne verblindete menschliche 1–5-Bewertung.

Normale Brillen, Reflexionen und teilweise sichtbare weitere Personen können die automatische Auswahl weiterhin täuschen. Hände, Sonnenbrillen, Masken und Haarverdeckungen sind nicht ausreichend abgesichert. Es gibt keine nach Erscheinungsgruppen annotierte Fairnessstudie. Die 253 akzeptierten Bilder sind deshalb eine vorläufige Arbeitsgalerie.

Kiefer-/Wangen-/Kinnoperationen sind kontrollierte 2D-Konturänderungen. Echte 3D-Form, anatomische Rundheit/Spitzheit und vollständige Frisurenänderungen werden nicht als gelöst ausgegeben. Die Stirnbearbeitung benötigt einen geeigneten sichtbaren Haaransatz; echte Segmentierungsabnahme ist noch offen. Lange fotografische Dialogserien und Referenzfallstudien mit menschlichen Korrekturen bleiben weitere Experimente.

## Empfohlene Abbildungen

1. `evaluation/results/local/05026-diagnose.png` und `.pdf`: Ursache, Schutz, tatsächliches Feld, Differenz, Ergebnis und Bewegungsgrößen.
2. `evaluation/results/local/interpolation.png` / `.pdf`: kontrollierter Vergleich der Resampling-Strategien, ausdrücklich synthetisch.
3. `evaluation/results/sequences/sequence.png` / `.pdf`: reale bestätigte Dialogfolge aus dem Browserexport.
4. `evaluation/results/methods/nose_shorter.png` / `.pdf`: methodisch ehrliche Übersicht einschließlich N/A und nicht ausgeführter Spalten; noch keine Qualitätsrangfolge.
5. `evaluation/results/language/rules.png` / `.pdf`: Kategorien der lokalen Regelsteuerung, deutlich als Regelsteuerung beschriften.

Vollständige Messdateien liegen unter `evaluation/results/local`, `methods`, `language`, `sequences`. Nach Ergänzung echter GPU-Vergleiche die entsprechenden Tabellen erweitern; leere Experimente nicht mit fiktiven Zahlen füllen.
# Ergänzung: neue Implementierung ist noch kein neues Modellergebnis

Im Folgeauftrag wurden 2D-Kieferangularität, Kinnrundheit/-spitzheit, Wangenknochendefinition, segmentierte Stirnhöhe, begrenzte generative Frisuren, Hand-/Sichtbarkeitssignale und ein exklusiver Colab-Modellpool ergänzt. Die GPU-/Proxy-/Modellabnahme übernimmt der Nutzer. Die nachfolgenden ursprünglichen Messwerte bleiben ihrem damaligen Code-/Promptstand zugeordnet.

Für den aktuellen `face-actions-v1.3`-Vertrag existieren **74 textuelle Fälle in einer separaten Datei**. Die älteren 62 Fälle sind im neuen Satz als bekannte Regression gekennzeichnet; neue Entwicklungsfälle sind kein frischer unabhängiger Test. Ein Qwen-Vergleich über 1.5B/4B/14B mit Rohdaten, CSV, Balkengrafik und Konfusionsmatrizen wird aus den späteren echten Läufen erzeugt. Historische Werte nicht als Resultat dieser neuen Vertragsversion ausgeben.

Einstieg und konkrete Notebook-Auswahl: [COLAB_START_HERE.md](../../COLAB_START_HERE.md). Neu vorbereitete Konturraster, Dialogfolgen, Referenzkandidaten und Retrievalvergleiche dürfen erst nach tatsächlicher Ausführung als gemessene Resultate auf das Poster.
