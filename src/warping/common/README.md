# Gemeinsame Bausteine der Warping-Editoren

`common` enthält Funktionen, die mehrere Gesichtsmerkmale benötigen: Parameter
prüfen, Markierungen erfassen, die Vorschau anzeigen, Verformungen berechnen und
Ergebnisse speichern. Dadurch müssen diese Aufgaben nicht für Nase, Lippen und
Ohren jeweils separat implementiert werden. Auch die neuen Segment-Editoren
verwenden diese Bausteine; die Übersicht steht unter
[Manuelle Segment-Editoren](../MANUELLE_SEGMENTE.md).

Die merkmalspezifische Bedeutung bleibt in den jeweiligen Unterordnern:
Was „Nasenflügel schmaler“, „Oberlippe dicker“ oder „Ohrläppchen länger“ bedeutet,
legen deren `parameters.py`, `model.py` und `shapes.py` fest.

## Aufgaben der Dateien

| Datei | Aufgabe |
| --- | --- |
| [`editor.py`](editor.py) | Gemeinsame Befehlszeilensteuerung für Nase, Lippen und Ohren. Lädt Bilder und Rezepte, wendet Presets an, startet die Vorschau und speichert Vergleiche sowie JSON-Dateien. Der Bildfingerabdruck verhindert, dass ein Rezept versehentlich auf ein anderes Original angewandt wird. |
| [`preview.py`](preview.py) | Drei Ansichten: unverändertes Original, Kontrollgeometrie und Ergebnis. Verwaltet Regler, Seitenauswahl, gekoppelte Ohren, Einflussradius und Übernehmen/Abbrechen. Bündelt schnelle Reglerbewegungen. |
| [`landmarks.py`](landmarks.py) | Führt durch die einmalige manuelle Markierung. Die Namen und Reihenfolge der Punkte liefert das jeweilige Gesichtsmerkmal. Enthält keine automatische Gesichtserkennung. |
| [`model.py`](model.py) | Gemeinsame Datenverträge: `Control` beschreibt einen Regler, `NumericParameters` prüft Zahlen und Wertebereiche, `FeatureSpec` beschreibt ein Gesichtsmerkmal. Prüft außerdem Landmarken, Konturen und gemeinsame Verschiebung/Drehung. |
| [`deformation.py`](deformation.py) | `warp_regions()` berechnet das gemeinsame Verformungsfeld für ausgewählte Regionen. Berücksichtigt Fixpunkte, Schutzpolygone, weiche Übergänge und Sicherheitsgrenzen. Tastet das Originalbild einmal abschließend ab. |
| [`limiting.py`](limiting.py) | Gemeinsame Stärkensuche für Regionen und Augen; berücksichtigt Zielkonturen beim Einflussbereich und setzt stationäre Randpunkte nur am äußeren Rand der vereinigten Einflussflächen. Jede regionale Stärke wird am vollständigen Feld geprüft. |
| [`geometry.py`](geometry.py) | Berechnet den vorzeichenbehafteten Abstand zu Polygonkonturen. Damit lassen sich geschützte Innenflächen und weiche Übergänge um sie beschreiben. |
| [`numerics.py`](numerics.py) | Mathematische Grundfunktionen: glatte Übergänge (`smootherstep`), kompakter RBF-Kern (`kernel`) und kubische Pixelinterpolation (`cubic`, `resample`). |
| `__init__.py` | Kennzeichnet den Ordner als Python-Paket. |

## Wie ein Bearbeitungslauf abläuft

Beispiel: Nase schmaler machen.

1. `nose/editor.py` übergibt seine Merkmalsbeschreibung `SPEC` an `common.editor.run()`.
2. Der gemeinsame Editor lädt das Original und die gespeicherten Markierungen
   oder startet die manuelle Punktwahl.
3. `nose/shapes.py` berechnet aus den Originalpunkten und den Nasenparametern
   die gewünschte Zielgeometrie.
4. `common/deformation.py` bestimmt daraus eine glatte Zuordnung von
   Ausgabekoordinaten zu Abtastpositionen im Originalbild.
5. Zu starke Stauchung, Dehnung oder ungültige Konturen führen zur Abschwächung
   oder Ablehnung der Änderung. Die tatsächlich verwendeten Zielpunkte werden protokolliert.
6. `common/numerics.py` interpoliert die betroffenen Originalpixel kubisch.
   Außerhalb der Bearbeitungsmaske werden Originalpixel unverändert übernommen.
7. Vorschau bzw. Editor zeigen oder speichern das Ergebnis und die Einstellungen.

Auch nach mehreren Reglerbewegungen wird immer wieder vom Original gerechnet.
Die Vorschau verformt nicht fortlaufend das bereits interpolierte Ergebnis.

## Welche Teile verwenden die Augen?

Die Augen nutzen `geometry.py`, `numerics.py` und `limiting.py`. Ihre Konturen, Iris-Schutzmodi,
Verformung, Vorschau und Befehlszeilensteuerung sind dagegen in [`eyes`](../eyes/README.md)
implementiert. Eine Änderung an `common/preview.py` betrifft deshalb Nase, Lippen
und Ohren; die Augenansicht müsste bei Bedarf gesondert angepasst werden.

## Was gehört in welchen Ordner?

- Ein neuer Nasenregler oder eine andere Nasen-Zielgeometrie gehört nach `nose/`.
- Änderungen an Lippen- bzw. Ohrformen gehören entsprechend nach `lips/` oder `ears/`.
- Allgemeine Verbesserungen an Rezeptverwaltung, Vorschau oder Verformungsberechnung
  für diese drei Merkmale gehören nach `common/`.
- Augen- und Irisschutz gehören nach `eyes/`.
- Allgemeine Pixelinterpolation und gemeinsame mathematische Funktionen gehören
  nach `common/numerics.py` bzw. `common/geometry.py`.

## Verwendung und Grenzen

`common` wird normalerweise nicht direkt als Programm gestartet. Die Merkmals-
Editoren liefern die benötigte Konfiguration. Startbefehle stehen in der
[zentralen Anleitung](../README.md).

Das Paket führt geometrische Bildverformungen aus. Es generiert keine neuen
Gesichtsdetails und enthält weder MaskGAN noch ein Sprachmodell. Die gemeinsame
Architektur kombiniert auch nicht automatisch Nase, Lippen, Ohren und Augen in
einem einzigen Bearbeitungslauf; die Editoren arbeiten derzeit je Gesichtsmerkmal.

Die Sicherheitsprüfungen auf dem Pixelraster erkennen problematische Verformungen,
garantieren aber keine anatomisch plausible Form. Schutzpolygone müssen passend
annotiert sein; es gibt keine automatische semantische Sperre aller Nachbarregionen.
