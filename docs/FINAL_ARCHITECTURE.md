# Architektur des finalisierten Forschungsprototyps

```mermaid
flowchart LR
  F[FFHQ-Teilordner: Originale nur lesen] --> Q[Inkrementelle Qualitätsprüfung]
  Q --> C[SQLite: Fingerprints, Landmarken, Qualitätswerte]
  C --> M[Manifest und manuelle Korrekturen]
  M --> I[Modellgebundene Embedding-Indizes]
  D[Deutsche Personenbeschreibung] --> R[Lokaler oder Colab-Textencoder]
  I --> R
  R --> G[Fünf Kandidaten und lokale Originalauswahl]
  G --> S[Gemeinsame Bildsitzung]
  U[Deutscher Änderungsdialog] --> V[Validierter Einzelauftrag oder geklärte Folge]
  V --> W[Lokales Warping: komponierte Rückwärtsfelder]
  V --> B[Lokale maskierte Farbanpassung]
  V --> P[SDXL: 3 oder 5 unabhängige Seeds]
  S --> W
  S --> B
  S --> P
  P --> A[Menschliche Kandidatenauswahl]
  W --> H[Bestätigter Verlauf: Undo und Redo]
  B --> H
  A --> H
  H --> S
  H --> E[PNG und Sitzungs-ZIP]
```

`src/data_pipeline` prüft Originale inkrementell, nutzt einen persistenten isolierten MediaPipe-Prozess und hält volle Punktwolken im SQLite-Cache. Der kompakte Export enthält Qualitätsmerkmale und normierte Gesichtsverhältnisse. Keine Originaldatei wird geschrieben.

Ein Embedding-Cache gehört zu Modellrevision, Tokenizer, Vorverarbeitung und Normalisierung. Vektoren werden anhand des Bildinhalts wiederverwendet; die Galeriezuordnung bleibt separat. Ein neuer Unterordner invalidiert nicht den gesamten Vektorspeicher. L2-normalisierte Matrixmultiplikation ist die Baseline; für 70.000 × 768 float32 wären die reinen Vektoren rechnerisch etwa 205 MiB groß. Das ist eine Speicherrechnung, keine gemessene Vollbestandslaufzeit. FAISS ist deshalb vorerst keine Pflichtabhängigkeit.

`IntegratedSession` validiert und bearbeitet den bestätigten aktuellen Stand. Geometriefelder werden korrekt als Funktionen komponiert: `F_neu(x) = F_alt(G_neu(x))`. Die Textur wird vom jeweiligen Referenzbild abgetastet. Farbe und bestätigte generative Änderungen beginnen eine neue Texturreferenz. Undo/Redo stellt Bild und zugehörige Geometrie wieder her; Erkennungscaches sind an Bildinhalte gebunden.

Generative Kandidaten teilen Bild, Maske, Prompt und übrige Parameter. Nur ihre Seeds unterscheiden sich. Sie bleiben außerhalb des Verlaufs, bis eine Variante ausdrücklich übernommen wird. Bildrevision und Batch-ID verhindern veraltete Übernahmen. Eine Übernahme erzeugt genau einen Verlaufsschritt; Fehler verändern den bestätigten Bildstand nicht.

Die Browseroberfläche und ihre HTTP-Warteschlange bleiben lokal. Optionale authentifizierte Colab-Dienste liefern Sprachinterpretation, Text-Bild-Suche oder Inpainting. Suchdienste erhalten nur Text und liefern IDs/Prüfsummen; Bildbearbeitung überträgt das aktuelle Bild samt freigegebener Maske. Es wurden in diesem Lauf keine externen Dienste gestartet und keine Bilder veröffentlicht.

Der vollständige GPU-Verbund ist noch nicht praktisch abgenommen. Der vorführbare lokale Teil umfasst Galerie, deutsche Grundsteuerung, Geometrie, Verlauf und Export. Quellen und tatsächliche Prüfgrenzen stehen im Abschlussbericht.
