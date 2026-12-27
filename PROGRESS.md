# Fortschritt – Finalisierung

## Rahmen und Befund
- Auftrag vollständig gelesen; bestehende Implementierungen/Branches geprüft.
- Relevante Retrieval-/Labor-/Appearance-/MaskGAN-/Kontext-Branches sind bereits in HEAD. Der zusätzliche Nasen-/Ohr-Fix hat dieselbe stabile Patch-ID wie HEAD; keine weitere Übernahme nötig.
- Nutzeränderungen: ungetrackte ZIPs, JSON, `external/`, `data/segmentation_test/diverse_test/`; nicht anfassen oder committen.
- Im ersten Lauf war `.git` schreibgeschützt. Nach ausdrücklichem Folgeauftrag Branch `feature/final-prototype-integration` erfolgreich angelegt; bisheriger Stand in `67b8bfe` lokal committet. Kein Push.
- `daten/` fehlt. Vorhandener FFHQ-Bestand: `../data/05000/`, 1000 PNGs einschließlich 05026.png. Verwendung schreibgeschützt.
- 8 GB RAM, 4 logische CPUs, Torch 2.14.1+cpu, kein CUDA; keine großen Downloads.
- Vorhanden: MediaPipe in isolierter Umgebung, FACER Torch-Hub-Checkpoints, Qwen2.5-1.5B/Qwen3-4B GGUF. HF-Standardcache fehlt.
- Bestehendes Studio als Grundlage bewahrt; Retrieval/Galerie und 3-/5-Kandidatenwahl integriert.

## Abgeschlossen und nachgewiesen
- Früher Edge-Durchlauf reproduziert 24-%-Nasenlimit auf 05026. Gerichteter Nasen-Lippen-Übergang: leicht/mittel 100 %, stark 86,9 %; Schutz/Sicherheitsprüfung erhalten.
- Qualitätsprüfung aller 1000 Bilder: 253 accepted / 741 review / 6 rejected. Erneut 1000 Cache-Treffer, 0 Filterungen.
- Zwei reale kleine Teilmengen plus Änderung einer Testkopie: 4 neu, dann 5 neu/3 Cache, danach 0 neu/8 Cache; Quell-SHA unverändert.
- Neue inkrementelle Embeddings mit Testencoder-Verträgen geprüft; echte HF-Gewichte fehlen.
- Reale Browserfolgen: Startwahl, Nase/Lippen/Kiefer, 05026 Kürzung→Breite→Lippen, Undo/Redo (auch Text), Differenz, PNG/ZIP, Desktop/Mobil; keine JS-Fehler/Überläufe.
- 3-/5-Kandidatenwahl im Browser mit ausdrücklich gekennzeichnetem Testadapter geprüft; keine echte Diffusion.
- 24 aktuelle Nasenversuche + 9 alte Kontrollversuche; 0 geänderte Lippenpixel in den aktuellen Versuchen. 18 reale geometrische Methodenfälle, synthetische Interpolationsreihen und reale Poster-Bildfolge gespeichert.
- 62 Sprachfälle: Regeln v1 58/62; v1.1 60/62 auf inzwischen bekannten Fällen. Historische Qwen-Rohantworten getrennt auditiert, 19/20 im face-actions-v1.1-Bericht bestätigt.
- Alte semantic-v1-Prompt-/Grammatikbasis erhalten; Notebook-Snapshots aktualisiert, historische Ausgaben bewahrt.
- Finale Gesamtsuite: 341 Tests erfolgreich (`.cache/final-validation/full-tests-final.log`). Offline-Dependency-Trockenlauf mit beiden Extras: keine Änderungen.
- QUICKSTART, Architektur, Modellinventar, POSTER_RESULTS und FINAL_REPORT vorhanden.

## Konkrete Blocker und Grenzen
- Git-Blocker im Folgeauftrag behoben; neue Arbeit wird in lokalen Commits festgehalten.
- Nur ca. 1 GB freier RAM, kein CUDA-Torch: neue Qwen-/FACER-/MaskGAN-Inferenz nicht sicher. Text-Bild-/SDXL-/FLUX-Gewichte fehlen.
- Colab-/GPU-/Tunnel-Läufe vorbereitet, nicht real ausgeführt. Keine Retrieval-Qualitätsmetriken ohne Gewichte/Relevanzurteile.
- Verdeckungsprüfung/Fairnessstudie, lange fotografische Reihen, menschliche Referenzfälle und bestimmte 3D-/Spezialformen bleiben offen; Einzelheiten im Abschlussbericht.

## Nachweisregeln
Implementiert, automatisiert geprüft, mit echten Gewichten geprüft und visuell geprüft werden im Abschlussbericht getrennt. Ersatzencoder/Ersatzdiffusion sind keine Modellqualitätsnachweise.

## Erneuter Masterprompt-Abgleich und Ergänzungen

- Nutzer übernimmt finale Colab-/GPU-Abnahme; Fokus auf ausführbarer Integration und einfacher Übergabe.
- Zusätzliche lokale 2D-Konturen: Kieferangularität, Kinnrundheit/-spitzheit, Wangenknochendefinition, segmentierte Stirnhöhe. In Schema, Prompt, Dialog, Browser, Warping und Evaluation integriert.
- Begrenzte generative Frisuren (kurz/lang/glatt/lockig/wellig) samt geprüfter Haarunterstützung und bestehendem 3/5-Seed-Prozess.
- Produktiver Fähigkeitsvertrag auf tatsächlich automatische Werkzeuge beschränkt; manuelle Altregler bleiben in ihren Editoren.
- Optional unabhängige Handüberlappung/FACER-Sichtbarkeit und Ausdruckssignale im Import; unbekannte Verdeckungen bleiben unbekannt.
- Vollständiges Browser-Studio als eigenständiges Colab-Notebook, inklusive statischer Assets, Hardwarediagnose, Modellcachepfad und Kernelproxy.
- Exklusive Modellverwaltung für Retrieval/Qwen/SDXL mit Freigabe vor Modellwechsel; Qwen-Profile 1.5B/4B/14B.
- Retrievalmatrix mit gleichen Teilmengen, zwei zusätzlichen Beschreibungen, Prompt-Ensemble und expliziter Geometrie; getrennte Legacy-/Modern-Notebooks gegen Paketkonflikte.
- Interaktive vier Dialogfolgen, Konturtests und Referenzkandidatenexport im Methoden-Notebook; Qwen-Vergleichstabelle/Diagramme aus echten Nutzerberichten erzeugbar.
- Historische 62 Sprachfälle erhalten; separater Satz `language_cases_v13.json` mit 74 Fällen, bekannte Regression ausdrücklich gekennzeichnet.
- `scripts/refresh_notebooks.py` aktualisiert alle Quellsnapshots und die Capability-Matrix mit einem Befehl.
- `COLAB_START_HERE.md`, `MASTERPROMPT_CHECKLIST.md` und `docs/CAPABILITIES.csv` machen Einstieg und Umfang im Baum sichtbar.
- Ergänzungsstand in `f21c57f` lokal committet: 60 geänderte/neue Dateien. Aktueller lokaler Prüflauf: **350 Tests erfolgreich**, Exit 0; `.cache/final-review/tests-final.log` und `tests-final.json`. JavaScript-Syntax/Python-Kompilation ebenfalls erfolgreich. Keine neue GPU-Inferenz ausgeführt.

## Colab-Rückmeldung: Drive-Anmeldung

- Nutzer meldet `credential propagation was unsuccessful` bei `drive.mount`, vor Projektinstallation/Inferenz.
- Setupfehler verständlich eingeordnet; keine stille Umschaltung des Datenroots.
- Vollständiges Notebook um eine direkte Bild-Uploadzelle für `USE_DRIVE=False` ergänzt. Temporäre Laufzeitablage ausdrücklich erklärt.
- Regression prüft, dass ein fehlgeschlagener Mount vor Paketinstallation stoppt und den Weg ohne Drive nennt. Tatsächlicher Google-Login bleibt außerhalb der lokalen Testmöglichkeiten.
- Alle 11 betroffenen Notebook-/Colab-Prüfungen erfolgreich; Quellsnapshots neu erzeugt und Syntax geprüft.

## Colab-Startablauf und vollständiger Bildbestand (12.12.2026)

- Startablauf neu geordnet: Paketinstallation und Import-/CUDA-Test in frischem Python vor Drive, Cachekonfiguration und Projektimport. Erfolgsmarker ist VM-lokal; einmaliger automatischer Kernelneustart nach erfolgreicher Installation, anschließend keine erneute Installation bei identischem Paketstand. Torch/Torchvision/Torchaudio/NumPy werden als vorhandene Colab-Binärbasis geschützt.
- Tatsächlichen HF_HUB_CACHE einschließlich geerbter Umgebungsüberschreibungen ausdrücklich gesetzt; Cacheverzeichnisse angelegt. Fehlender Modellcache in der Diagnose wird als normaler Erststart gemeldet.
- Im Quellsnapshot fehlte `src/landmarks/uv.lock`, obwohl der Qualitätsimport diese Datei für die Filteridentität liest. Datei jetzt eingebettet und durch einen Import-/Embeddingtest aus dem wirklich entpackten Snapshot abgesichert.
- Standard: alle FFHQ-Teilordner dauerhaft unter Drive/daten; vollständige inkrementelle Arbeitskopie auf Colabs lokaler Platte. Vorab Platzprüfung, Originale unverändert, sichere Wiederaufnahme unterbrochener Kopien. `IMPORT_LIMIT=None`, Batchgröße 4 ausdrücklich ohne Bestandslimit. Hinweise auf einen regulären Acht-Bilder-Import entfernt.
- Qualitätsimport und Indexberechnung getrennt, Ausgaben für Anzahl freigegebener Bilder, neu berechnete Vektoren und Cachetreffer. Fehlende akzeptierte Bilder vor dem Laden des Encoders erklärt. Retrieval-Evaluation stellt den temporären Bildbestand aus Drive nach einer neuen VM wieder her.
- Lokal aus entpacktem Notebook-Quellpaket mit **13 echten FFHQ-Bildern und echtem MediaPipe** geprüft: 13 verarbeitet, 5 accepted, 8 review, keine Bildfehler. Zweiter Lauf: 0 erneut gefiltert, 13 Cachetreffer. Bericht: `.cache/colab-hardening/real-snapshot/real-report.json`.
- Separater Snapshot-Test mit Testencoder: zunächst 13 Bilder vollständig eingebettet; nach einem neuen und einem geänderten Bild Gesamtzahl 14, genau 2 erneut gefiltert/eingebettet und 12 Cachetreffer. Keine echte SigLIP-/Qwen-/SDXL-Inferenz daraus abgeleitet.
- Echter Edge-Browserdurchlauf mit FFHQ und MediaPipe: Startbildwahl, deutsche Bearbeitungsfolge, Undo/Redo, Differenzansicht, PNG-/ZIP-Export und mobile Ansicht erfolgreich; keine JavaScript-Fehler. Bericht: `.cache/colab-hardening/browser/report.json`. Ein anschließender Windows-Konsolenfehler beim Drucken eines Pfeilzeichens im Testskript wurde mit ASCII-sicherer Konsolenausgabe behoben; die Browserprüfungen waren bereits abgeschlossen.
- Tatsächliche Google-Anmeldung, Colab-Kernelneustart und dortige GPU-Modelle können lokal nicht ausgeführt werden. Diese Grenzen bleiben ausdrücklich offen; kein Anspruch auf einen bereits erfolgreichen vollständigen Colab-Lauf.
- Abschließende gezielte Prüfung: **28 Tests erfolgreich**, einschließlich der tatsächlich generierten Installationszelle mit simuliertem Kernelwechsel, vollständigem Snapshot-Import/Index und bestehender Pipeline. Generierte Notebooks stimmen mit ihren Generatoren überein; Codezellen kompilieren. Python-Kompilation der geänderten Start-/Datenmodule ebenfalls erfolgreich.

## Dialogkorrektur nach realem Nutzerdurchlauf: face-actions-v1.4

- Gemeldete Fehler: unnötige Seitenfragen für Kiefer/Kinn und pluralische Augen, Kieferbreite statt spitzem Kinn, unaufgelöste Lippen-Dimension, generische Hilfe und technische Rückmeldungen.
- Modellprompt präzisiert: ganze Kiefer-/Kinnkontur ohne Seitenfrage, explizit einseitige Wünsche nicht still beidseitig ausführen; Kinnrundung von Kieferbreite getrennt. Neue Merkmale und Intensitäten überschreiben vorherige Bearbeitungen. Vertikale Lippen-/Brauen-Dicke getrennt von Mundbreite/Brauenlänge; „beide Lippen“ klärt allein den Umfang.
- Anwendungsprüfung in `dialogue_policy.py`: widersprüchliche Modellantwort einmal neu anfordern, danach sichere Rückfrage ohne Bildänderung. Keine regelbasierte Ersetzung einer falschen Modellaktion durch eine angeblich korrekte Qwen-Aktion. Erste und zweite Antwort in der aktuellen Dialogdiagnose verfügbar.
- Offene Rückfragen speichern die Nutzerangaben getrennt vom Assistententext. Ein explizites neues Merkmal ersetzt den offenen alten Bezug; eine bestätigte beidseitige Bearbeitung kann nach einer einseitigen Anfrage ausdrücklich freigegeben werden.
- Konkrete Kiefer-/Kinn-/Wangen-/Stirnhilfe direkt aus dem erlaubten Katalog, ohne LLM-Ladezeit. Rückmeldungen benennen sichtbare Änderung und betroffene Kontur. Kleine Rundungs-/Begrenzungswerte bleiben in den Werkzeugdetails; deutliche Begrenzung wird weiter verständlich erwähnt.
- 13 neue lokale Dialog-/Umfangs-/Geometrietests erfolgreich, einschließlich wiederholt falscher Modellantwort ohne Pixeländerung und unveränderter Kiefer-Eckpunkte beim eigenen Kinnregler. Sprachantworten sind dabei kontrollierte Testantworten, keine neuen Qwen-Inferenzergebnisse.
- 20 bekannte Nutzerdialog-Regressionen in `language_cases_v14_dialogue.json`; automatische zusätzliche Rohmodellprüfung im Qwen-Vergleichsnotebook unter `evaluation/results/dialogue-v14/`. Historische Fälle bleiben erhalten; keine neue Held-out-Behauptung.
- Vollständiger echter Edge-Durchlauf mit FFHQ/MediaPipe erfolgreich, ohne JavaScript-Fehler. Zusätzlich konkrete Kiefer-/Gesichtshilfe ohne Änderung, echter `chin_roundness`-Schritt und Brauen-Dimensionsrückfrage ohne weiteren Bildschritt geprüft. Berichte/Screenshot: `.cache/dialogue-review/browser/`.
- Neue echte Qwen-/SDXL-GPU-Inferenz bleibt dem Nutzerlauf vorbehalten. Aktualisierte Notebook-Datei erforderlich; auf der gemeldeten 15-GB-GPU für Qwen3-14B weiterhin `PRELOAD_MODELS=False` verwenden.

## Nutzerdialog vom 13.12.2026: face-actions-v1.5

- Echte Kontextfehler korrigiert: vollständige neue Wünsche ersetzen offene Fragen auch innerhalb desselben Merkmals; kurze Antworten behalten den ursprünglichen Änderungswunsch. Neue vollständige Wünsche erhalten keinen unnötigen vorigen Auftrag als Anker. „Und“ trennt nur vollständige unabhängige Wünsche, keine koordinierten Substantive oder Farberhalt-Bedingungen.
- Qwen-Prompt für Amorbogen/Oberlippe, Lidöffnung/pluralische Augen, relative Haarhelligkeit und deklarative lockige Haare präzisiert. Farberhalt ist Bestandteil des Frisurauftrags. Semantische Widersprüche werden einmal zur Neuinterpretation zurückgegeben; keine nachträgliche regelbasierte Ersetzung einer Qwen-Aktion. Ungültige/fehlende JSON-Entscheidungen verursachen keinen ungefangenen Zugriff auf `None`.
- Eigener `chin_angularity`-Regler für die lokale 2D-Kinnunterkante. Kieferecken, Kinnbreite und Spitzenposition bleiben in den Zielknoten unverändert; glatte Warpfelder können benachbarte Pixel beeinflussen. Isolierte Nasenspitzenlänge und Abflachung in der Tiefe bleiben nicht unterstützt, mit Erklärung statt wiederholter Scheinauswahl.
- Rückmeldungen nennen Amorbogen, Nasenflügel/-rücken, Lidöffnung und Augenbrauenhöhe verständlich. Modellrequest, Rohantwort, tatsächliche Modellmetadaten und beide Neuinterpretationsversuche bleiben in ZIP/JSON erhalten, einschließlich abgelehnter Dialogzüge. Die Studiozelle zeigt die konfigurierte Modellkennung und aktuelle Prompt-Version.
- 22 zusätzliche bekannte Regressionen in `evaluation/datasets/language_cases_v15_dialogue.json`; Colab-Vergleich wertet das Rohmodell ohne Anwendungsprüfung aus. Historische Benchmark-Prompt-/Schema-/Fallhashes bleiben unverändert. Keine Behauptung über neue unbekannte Testfälle oder gemessene Qwen-Verbesserung.
- Abschließende gezielte Prüfung: **87 Tests erfolgreich**, einschließlich Dialogzuständen, Geometrie/Pixelschutz, Auftragsverträgen, HTTP-Oberfläche, Exporten, aktuellen Notebook-Snapshots und historischen Benchmark-Hashes. Keine vollständige Testsuite und keine neue GPU-Inferenz behauptet.
- Echter Edge-Browserdurchlauf mit FFHQ `05026.png`, echtem MediaPipe aus der vorhandenen isolierten lokalen Umgebung und realen Warps erfolgreich: alte Nasenspitzenfrage durch Nasenflügelwunsch ersetzt; Kinnkantigkeit, Amorbogen und Augenbrauenhöhe ausgeführt; Undo/Redo, Differenzansicht, PNG/ZIP, mobile Ansicht, keine JavaScript-Fehler. Sprachentscheidungen waren ausdrücklich kontrollierte Testantworten. Bericht, Screenshot und ZIP unter `.cache/dialogue-v15-review/`.
- Neuer echter Qwen-/SDXL-Lauf bleibt der Colab-Abnahme vorbehalten. Ein Unterschied zwischen GPU-Sitzungen lässt sich aus dem kopierten Dialog ohne tatsächliche Modellkennung, Revision, Quantisierung und Prompt-Version nicht zuordnen.

## 70.000-Bilder-Filter: begrenzte Parallelität und weniger Drive-I/O

- Der Standardfilter verwendet jetzt mehrere dauerhaft geladene, isolierte MediaPipe-CPU-Prozesse. Auto wählt höchstens vier anhand von sichtbaren CPUs und freiem RAM; explizit sind 1–16 mit Sicherheitsbegrenzung möglich. Kleine Threadpools koordinieren die Prozesse, nur der Hauptprozess schreibt SQLite. Optionale große FACER-Prüfung bleibt seriell im bisherigen Anwendungsumfeld.
- Neue Standardbilder werden einmal gelesen, daraus gehasht, dekodiert und geprüft. Keine volle Datensatzkopie, keine Änderung der Originale, keine GPU- oder großen Modelldownloads. Neue DB-Einträge speichern Qualitätswerte ohne die vollständigen 478 Punktkoordinaten; alte Einträge bleiben lesbar.
- Einstellbare, begrenzte Warteschlange (Notebook: 32, alternativ 50), gebündelte SQLite-Transaktionen (100 Ergebnisse), weniger Notebook-Ausgaben, schnellere Dateiliste mit DirEntry-Metadaten. CPU-/RAM-Planung und Mindest-RAM-Prüfung vor dem Prozessstart. Warteschlangengröße ist keine Bilder/s-Angabe.
- Prozesszahl, Warteschlangengröße und Speicherintervall ändern keine Qualitätsgrenzen und keine Filteridentität. Bereits gespeicherte Ergebnisse/Embeddings bleiben gültig. Kontrollierter Abbruch commitet übernommene Ergebnisse; nach hartem Kernelabbruch können letzte Transaktion und ausstehende Aufträge erneut anfallen.
- Fortschritt: tatsächlicher Durchsatz neuer Prüfungen, Cachetreffer, vorläufige Review-Zahl und grobe ETA. `statistics.json` und eine neue Notebookzelle nennen Review-Gründe. Häufige Gründe des früheren lokalen 1.000er-Berichts waren Mundöffnung (559) und Yaw (255), nicht als Auswertung des aktuellen 70.000er-Bestands ausgegeben. Keine automatische Lockerung der Filterregeln.
- Filter- und vollständiges Studio-Notebook sowie alle abhängigen Quellsnapshots neu erzeugt. CLI ergänzt: `--workers auto --batch-size 50 --checkpoint-every 100`. Aktualisierungsanleitung verlangt alten Lauf stoppen und exakt dieselben Quell-/Cachepfade verwenden, keine zwei Notebookkopien auf demselben Cache.
- **38 gezielte Tests erfolgreich:** echte Datei-/SQLite-Operationen mit kontrollierten Landmarken, Parallelitäts-/Warteschlangenbegrenzung, gleiche serielle/parallele Entscheidungen und Fingerprints, Wiederaufnahme, kompakte Einträge, Worker-Protokoll/Modellwiederverwendung/Diagnoseausgaben, Notebook-Snapshots und bestehende Integrationsregeln. CLI-Hilfe erfolgreich geprüft.
- Echten lokalen MediaPipe-Durchsatzlauf auf 80 vorhandenen FFHQ-Bildern vor Modellstart abgebrochen: nur etwa 0,37 GB RAM frei, unter der 512-MiB-Mindestprüfung. Keine Schutzumgehung und keine erfundene Durchsatzmessung. Vorbereiteter Versuch und Blocker unter `.cache/filter-throughput/`. Reale Parallelleistung in Colab/über Drive und das Ziel 20–50 Bilder/s bleiben ungemessen.
