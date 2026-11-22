# FACER-Segmente: gewünschte Form- und Ausrichtungsänderungen

## Umsetzungsstand nach Erweiterung

Accessoires (`eyeg`, `hat`, `earr`, `neck_l`) bleiben auf Nutzerwunsch zunächst
ausgenommen. Die Abschnitte unten bleiben als ursprüngliche Ideensammlung erhalten.
Sinnvolle Teilmengen für die übrigen Klassen sind jetzt als manuelle Editoren
implementiert; die Zuordnung und Startbefehle stehen in
[Manuelle Segment-Editoren](MANUELLE_SEGMENTE.md). Hintergrund wird geschützt,
Kleidung auf den lokalen Kragenbereich begrenzt. Augen haben jetzt `size` als
Zahlenregler; Originalbilder werden standardmäßig gespeichert.
Die Aussage „Vorhanden“ in der ursprünglichen Liste bezieht sich auf den damaligen
Codebestand. Automatisierte Tests der Erweiterung ersetzen noch keine visuelle
Bewertung auf echten Gesichtern. Automatische Landmarken sind zurückgestellt.

Stand: 21.11.2026. Diese Liste ist ein fachlicher Entwurf für die nächsten
Warping-Schritte, kein Nachweis bereits funktionierender Operationen.
Ziel ist eine steuerbare Vielfalt individueller Formen einschließlich natürlicher
Asymmetrien. Es wird keine Gesichtsform als Standard oder Ideal bewertet.

## Grundlage und Lesart

- Im Projekt wird ausdrücklich `farl/celebm/448` geladen, nicht die FACER-Standardkonfiguration `lapa/448`.
- Die folgenden 19 Klassen und IDs wurden mit der installierten FACER-Datei
  `.venv/Lib/site-packages/facer/face_parsing/farl.py` abgeglichen.
  Die Projektzuordnung steht in [labels.py](../maskgan/labels.py), die Modellwahl
  in [segmentation_utils.py](../segmentation/segmentation_utils.py).
- Die IDs gelten für diese Konfiguration. Im späteren Aufruf Klassen anhand
  von `parser.label_names` auflösen, nicht IDs anderer Modelle übernehmen.
- `rr/lr`, `rb/lb` und `re/le` sind die rechten/linken Modellklassen.
  Ihre Zuordnung zu `image-left` und `image-right` muss anhand der tatsächlichen
  Bildkoordinaten und Spiegelung geprüft werden. Die Begriffe nicht gleichsetzen.
- **Vorhanden** bedeutet: Im Quellcode ist ein entsprechender Parameter definiert.
  Es bedeutet nicht, dass seine Wirkung auf realen Bildern hier geprüft wurde.
- **Vorschlag** bedeutet: gewünschte Erweiterung, noch keine zugesicherte Funktion.
- **Grenze** benennt Änderungen, die aus einer sichtbaren 2D-Fläche allein nicht
  zuverlässig entstehen können. Warping verschiebt vorhandene Pixel; es erfindet keine verdeckte Anatomie.
- Für gepaarte Merkmale sollen Änderungen gemeinsam und getrennt pro Bildseite
  möglich sein. Asymmetrie soll erhalten oder gezielt verändert werden können.

## Liste pro Segment

### 0 — `background`: Hintergrund

- Keine anatomische Formänderung als eigene Operation.
- Möglichst als feste Umgebung schützen; Verformungen an Haaren, Ohren und
  Gesichtskontur müssen weich auslaufen, ohne gerade Hintergrundlinien zu verbiegen.
- Grenze: Wird die Silhouette verkleinert, fehlen eventuell Hintergrundpixel.
  Größere freigelegte Flächen benötigen Rekonstruktion statt bloßem Warping.

### 1 — `neck`: Hals

- Vorschlag: Halsbreite vergrößern/verkleinern; beide Seiten unabhängig verändern.
- Vorschlag: Sichtbare Halslänge strecken/stauchen; seitliche Kontur gerader oder gewölbter formen.
- Vorschlag: Neigung und seitlichen Versatz gegenüber dem Kopf moderat ändern.
- Benötigt: Kinn-/Kiefergrenze, seitliche Halskonturen und Übergang zu Schultern/Kleidung.
- Grenze: Keine echte Kopf- oder Halsdrehung; verdeckte Haut und Kleidung nicht rekonstruierbar.

### 2 — `face`: Gesichtsfläche / Haut

- Vorschlag: Gesamtbreite und Gesichtslänge getrennt verändern.
- Vorschlag: Schläfen-, Wangen- und Kieferbreite unabhängig steuern.
- Vorschlag: Kinnbreite, Kinnlänge, Rundung und seitlichen Kinnversatz ändern.
- Vorschlag: Kieferkontur weicher/runder oder kantiger formen; Kieferwinkel verschieben.
- Vorschlag: Wangenkontur voller/flacher und höhere/tiefere sichtbare Wölbung gestalten.
- Vorschlag: Stirnhöhe/-breite über die gemeinsame Grenze mit Haaren steuern.
- Vorschlag: Linke/rechte Kontur unabhängig verändern und vorhandene Asymmetrie erhalten.
- Benötigt: Zusätzliche Landmarken für Kinn, Kieferwinkel, Wangen und Stirn.
  Diese Bereiche sind keine getrennten FACER-Klassen. Innere Merkmale müssen
  bei Konturänderungen gezielt geschützt oder konsistent mitgeführt werden.
- Grenze: Sichtbare Wangenbreite ist keine echte 3D-Wangenprojektion;
  Hautfarbe, Falten, Bartdichte und Beleuchtung sind keine geometrischen Regler.

### 3 — `cloth`: Kleidung

- Keine anatomische Formänderung als eigene Operation.
- Vorschlag: Kragen und Schulterübergang bei Halsänderungen kontrolliert mitführen.
- Üblicherweise Muster, Nähte und äußere Kleidungsgrenzen schützen.
- Grenze: Ein anderer Kragen oder Kleidungsstil erfordert neue Bildinhalte.

### 4 — `rr`: rechtes Ohr

- Vorhanden: Gesamtgröße, Breite, Höhe, obere Ohrbreite, Läppchengröße und -länge.
- Vorhanden: Neigung, horizontaler/vertikaler Versatz, Abstand und seitliche Ausladung als 2D-Näherung.
- Vorschlag: Außenkontur runder/länglicher gestalten; oberen Rand und unteren Ansatz unabhängig positionieren.
- Vorschlag: Sichtbaren Läppchenansatz geometrisch variieren, sofern die Kontur dies hergibt.
- Benötigt: Sichtbare Außenkontur, Kopfansatz und Läppchenpunkte; Schmuck separat behandeln.
- Grenze: Angewachsenes/freies Läppchen lässt sich nicht beliebig ineinander überführen;
  neue Falten, verdeckte Ohrteile und echte Absteh-Winkel benötigen mehr als 2D-Warping.

### 5 — `lr`: linkes Ohr

- Dieselben gewünschten und vorhandenen Operationen wie beim rechten Ohr.
- Unabhängige Größe, Kontur, Läppchenform, Position und Neigung ermöglichen.
- Benötigt: Eigene sichtbare Landmarken; keine Punkte durch Spiegelung eines verdeckten Ohrs erfinden.
- Grenze: Fehlende oder verdeckte Ohrregion als nicht bearbeitbar melden.

### 6 — `rb`: rechte Augenbraue

- Vorschlag: Länge, Dicke und Abstand zum Auge verändern.
- Vorschlag: Bogenhöhe und Lage des höchsten Punkts zwischen innen und außen verschieben.
- Vorschlag: Verlauf gerader, runder oder winkliger gestalten.
- Vorschlag: Inneren Ansatz und äußeres Ende unabhängig heben/senken;
  Gesamtausrichtung und horizontalen/vertikalen Versatz ändern.
- Vorschlag: Verjüngung des äußeren Endes und Fülle des inneren Ansatzes steuern.
- Benötigt: Anfang, Ende, oberer/unterer Rand und Bogenpunkt; Auge und Stirnübergang schützen.
- Grenze: Haardichte, Haarwuchsrichtung, Farbe oder getrennte Einzelhaare sind keine reinen Warp-Änderungen.

### 7 — `lb`: linke Augenbraue

- Dieselben gewünschten Operationen wie bei der rechten Augenbraue.
- Eigene Bogenhöhe, Länge, Dicke und Neigung für natürliche Asymmetrie zulassen.
- Vorschlag: Brauenabstand über beide inneren Ansatzpunkte gemeinsam steuern.
- Benötigt: Separate Kontur und Landmarken; keine automatische Symmetrisierung.

### 8 — `re`: rechtes Auge

- Vorhanden: Breite und Lidöffnung; Ober- und Unterlid getrennt verändern.
- Vorhanden: Ober-/Unterlidkrümmung, inneren/äußeren Augenwinkel anheben/senken und Neigung ändern.
- Vorhanden: Horizontaler/vertikaler Versatz und Augenabstand.
- Vorhanden: Irisgröße und Blickverschiebung mit den Einschränkungen des Iris-Modus.
- Vorschlag: Eine klar definierte Operation „Augengröße“ anbieten, die Breite und
  Öffnung koordiniert verändert. Derzeit sind dies getrennte Regler, kein einzelner Größenparameter.
- Vorschlag: Runde, längliche oder stärker zulaufende sichtbare Lidkontur durch
  nachvollziehbare Kombinationen der einzelnen Regler erzeugen.
- Benötigt: Augenwinkel und getrennte Lidkonturen; Iriszentrum/-rand zusätzlich
  erkennen, denn die Augenklasse trennt Iris, Pupille und Lederhaut nicht.
- Grenze: Lidfalte, verdeckte Lidfläche, neue Wimpern und echte Blickrotation
  entstehen nicht aus der Segmentmaske. Starkes Öffnen kann fehlende Augeninhalte sichtbar machen.

### 9 — `le`: linkes Auge

- Dieselben gewünschten und vorhandenen Operationen wie beim rechten Auge.
- Eigene Öffnung, Breite, Lidkrümmung und Neigung ermöglichen.
- Gemeinsame Größen-/Abstandsänderungen sollen die gewählte Asymmetrie erhalten.
- Benötigt: Separate Landmarken und Iriserkennung; beide Augen bei gemeinsamen
  Änderungen auf Überschneidungen mit Nase und Brauen prüfen.

### 10 — `nose`: Nase

- Vorhanden: Gesamtbreite und sichtbare Länge/Höhe.
- Vorhanden: Nasenrücken-, Nasenflügel- und Spitzenbreite getrennt verändern.
- Vorhanden: Spitze anheben/senken, Nasenlochabstand und Nasenlochhebung.
- Vorhanden: Neigung und horizontaler/vertikaler Versatz.
- Vorschlag: Linken/rechten Nasenflügel unabhängig verbreitern und anheben.
- Vorschlag: Mittellinienverlauf beziehungsweise seitlichen Spitzenversatz
  verändern, statt dafür die ganze Nase zu drehen.
- Vorschlag: Sichtbare Spitzenkontur runder/schmaler und Nasenlochkonturen
  breiter/höher gestalten, sofern diese zuverlässig erkannt werden.
- Benötigt: Nasenwurzel, Rücken, Spitze, Flügel, Unterkante und sichtbare
  Nasenlochpunkte. Die eine Nasenklasse liefert diese Unterteilung nicht.
- Grenze: Höcker, Nasenrückenprofil, Spitzenprojektion und echte Auf-/Abrotation
  sind 3D-Eigenschaften; aus einer frontalen Maske nicht zuverlässig steuerbar.

### 11 — `imouth`: Mundinnenraum

- Vorhanden im Lippenmodell: Einen bereits vorhandenen Mundspalt skalieren (`opening`).
- Vorschlag: Sichtbare Spaltbreite, -höhe und Krümmung gemeinsam mit den Lippen verändern.
- Vorschlag: Asymmetrische Öffnung über getrennte Mundwinkel-/Konturpunkte steuern.
- Benötigt: Innere Ober-/Unterlippenkante und Mundwinkel; Lippen und Innenraum
  als zusammenhängende Geometrie behandeln.
- Grenze: Einen geschlossenen Mund nicht durch Skalierung „öffnen“;
  Zähne, Zunge und verdeckter Mundinnenraum fehlen. Zähne sind keine eigene FACER-Klasse.

### 12 — `llip`: Unterlippe

- Vorhanden: Unterlippendicke unabhängig von der Oberlippe (`lower_thickness`).
- Vorhanden im gemeinsamen Lippenmodell: Mundbreite, gemeinsame/getrennte
  Mundwinkelhebung, Neigung und horizontaler/vertikaler Versatz.
- Vorschlag: Mittlere Fülle gegenüber seitlicher Dicke getrennt verändern.
- Vorschlag: Untere Kontur flacher/runder gestalten und links/rechts unterschiedlich formen.
- Benötigt: Äußere Unterlippenkontur, innere Kante, Mitte und gemeinsame Mundwinkel.
- Grenze: Lippenfarbe, Textur, feuchte Glanzstellen und echte Vorwölbung benötigen andere Verfahren.

### 13 — `ulip`: Oberlippe

- Vorhanden: Oberlippendicke unabhängig von der Unterlippe (`upper_thickness`).
- Vorhanden: Höhe und Breite des Amorbogens sowie die gemeinsamen Lippenregler.
- Vorschlag: Mittlere Einbuchtung und seitliche Bögen getrennt stärker/schwächer ausprägen.
- Vorschlag: Linke/rechte Lippenhälfte in Fülle und Kontur unabhängig verändern.
- Vorschlag: Abstand zur Nase durch abgestimmte Lippenposition und Hautverformung ändern.
- Benötigt: Amorbogenpunkte, äußere Oberlippenkontur, innere Kante und Mundwinkel.
- Grenze: Philtrum ist keine eigene Klasse; seine Konturen brauchen zusätzliche
  Landmarken. Andere Lippenkonturen dürfen nicht durch reine Verschiebung kollabieren.

### 14 — `hair`: Haare

- Vorschlag: Sichtbare Gesamtsilhouette breiter/schmaler oder höher/flacher formen.
- Vorschlag: Seitliches Volumen links/rechts unabhängig verändern.
- Vorschlag: Haaransatz anheben/absenken sowie Stirnkontur runder, gerader oder stärker zurückweichend gestalten.
- Vorschlag: Vorhandenen Scheitel oder sichtbaren Pony moderat verschieben/neigen,
  sofern zusätzliche Konturen beziehungsweise Landmarken vorliegen.
- Benötigt: Haaraußenkontur und Haar-Haut-Grenze; Augenbrauen, Ohren und Accessoires schützen.
- Grenze: Haarlänge nur innerhalb vorhandener Textur begrenzt streckbar;
  neue Frisuren, Lockenstruktur, Dichte, Haarfarbe oder ein neuer Scheitel benötigen Synthese.
  Bart und Schnurrbart sind keine eigenen Klassen dieser Konfiguration.

### 15 — `eyeg`: Brille

- Vorschlag: Sitz horizontal/vertikal verschieben, Gesamtneigung und Größe ändern.
- Vorschlag: Glasbreite/-höhe, Stegbreite und Abstand der beiden sichtbaren Gläser steuern.
- Benötigt: Zusätzliche Teilkonturen für Gläser, Steg und Bügel; die einzelne
  Brillenklasse garantiert diese Unterteilung nicht.
- Bei Augen-/Nasenänderungen ausdrücklich zwischen Mitführen und Fixieren wählen.
- Grenze: Rahmen möglichst als starres beziehungsweise gekoppeltes Objekt behandeln;
  neue Rahmenformen, Reflexionen und durch die Brille verdeckte Augen nicht durch Warping erfinden.

### 16 — `hat`: Hut / Kopfbedeckung

- Vorschlag: Sitz, Neigung sowie sichtbare Breite und Höhe verändern.
- Vorschlag: Vorhandenen Rand oder Schirm moderat verlängern/verkürzen und neigen.
- Benötigt: Zusätzliche Rand-/Schirmkonturen sowie Kontaktgrenze zu Kopf und Haaren.
- Üblicherweise bei Gesichtsänderungen schützen oder als zusammenhängendes Objekt mitführen.
- Grenze: Andere Kopfbedeckungsart und freigelegte Haare erfordern neue Bildinhalte.

### 17 — `earr`: Ohrringe / Ohrschmuck

- Vorschlag: Position und Ausrichtung am jeweiligen Ohransatz anpassen.
- Vorschlag: Größe, sichtbare Länge und Breite ändern; beide Seiten getrennt steuern.
- Benötigt: Objekte pro Bildseite trennen und Befestigungspunkt erkennen;
  eine gemeinsame Schmuckklasse reicht für die Zuordnung allein nicht aus.
- Bei Ohrverformung Schmuckform möglichst erhalten und nur gezielt mitführen.
- Grenze: Schmuckwechsel und verdeckte Schmuckteile benötigen Synthese;
  größere Größenänderungen verzerren Materialstruktur und Reflexionen.

### 18 — `neck_l`: Halskette / Halsschmuck

- Vorschlag: Sitzhöhe, seitlichen Versatz und Neigung ändern.
- Vorschlag: Sichtbare Bogenbreite/-tiefe an eine geänderte Halskontur anpassen.
- Vorschlag: Vorhandenen Anhänger separat skalieren/positionieren, wenn er zusätzlich erkannt wird.
- Benötigt: Kettenverlauf und gegebenenfalls Anhänger; Hals- und Kleidungsgrenzen beachten.
- Grenze: Kettenstruktur, neuer Schmuck und verdeckte Teile entstehen nicht durch Warping.

## Gemeinsame Anforderungen an spätere Operationen

- Jede unterstützte geometrische Änderung erhält einen dokumentierten Zahlenparameter
  mit eindeutigem Neutralwert, Einheit, Richtung und geprüftem Wertebereich.
- Vorschlag für die Konvention: Faktoren mit `1 = unverändert`, Verschiebungen
  und Winkel mit `0 = unverändert`. Pixel, Grad und relative Größen explizit
  unterscheiden. Das ist ein Zielvertrag, noch keine vollständig einheitliche API.
- Begriffe wie „runder“ oder „größer“ müssen in messbare Zielgeometrie übersetzt
  werden; ein numerischer Wert allein definiert die gewünschte Wirkung nicht.
- Automatische Landmarken müssen zur Punktreihenfolge des jeweiligen Warp-Modells
  passen. Eine Segmentmaske liefert Flächen, nicht automatisch semantisch korrekte Kontrollpunkte.
- Fehlende, zu kleine oder verdeckte Regionen erkennen; bei unzureichenden Punkten
  nachvollziehbar abbrechen beziehungsweise manuelle Korrektur anbieten.
- Original, Landmarken und Ausgangsparameter festhalten; Varianten stets aus dem
  Original berechnen und nicht wiederholt das letzte Ergebnis interpolieren.
- Nachbarsegmente und feste Punkte schützen; Überschneidungen, Konturkreuzungen,
  Stauchungen und Bildgrenzen prüfen. Angeforderte und tatsächlich angewandte
  Stärke separat ausweisen. Geometrische Prüfungen ersetzen keine Sichtprüfung.
- Ausgangsbild und Ergebnis pro Lauf speichern; JSON mit Operation, Zahlenwert,
  Einheit, Landmarken, Quellbildbezug und tatsächlicher Stärke ablegen.
- Die absoluten Pfade zu Original, Ergebnis und JSON im Terminal ausgeben.
  Aktuell nennt die Warping-Anleitung `original.png` nur als Diagnoseausgabe;
  die gewünschte dauerhafte Speicherung des Ausgangsbilds muss daher noch geprüft/vereinheitlicht werden.

## Erste Prüfreihenfolge für das Tagesziel

1. **Nasenbreite:** `NoseParameters.width`; kleinere, neutrale und größere Werte
   vergleichen. Gesamtbreite von Flügel-/Rücken-/Spitzenbreite unterscheiden.
2. **Lippendicke:** `LipParameters.upper_thickness` und `lower_thickness`
   unabhängig prüfen; Mundwinkel, Mundspalt und jeweils andere Lippe kontrollieren.
3. **Augengröße:** Breite (`width`) und Öffnung (`opening`) erst getrennt,
   dann als definierte gemeinsame Größenänderung prüfen; Iris-Modus festhalten.
4. Passende automatische Landmarken für diese drei Merkmale entwickeln beziehungsweise
   vorhandene Erkennung anbinden und vor dem Warping validieren.
5. Gemeinsamen numerischen Aufruf, gespeichertes Original/Ergebnis/JSON und
   Terminalausgabe der Pfade an allen unterstützten Operationen überprüfen.

Für jeden Prüffall festhalten: Bild und Sichtbarkeit, Parameter/Neutralwert,
angeforderte Änderung, gemessene Änderung, tatsächlich angewandte Stärke,
Nachbarverformung und visuelle Bewertung. Frontalansichten, leichte Neigungen,
Asymmetrien und Verdeckungen einbeziehen. Eine im Code vorhandene Eigenschaft
erst nach dieser Prüfung als funktionierend dokumentieren.

## Quellcode für den bisherigen Parameterbestand

- [Nase](nose/parameters.py)
- [Lippen](lips/parameters.py)
- [Augen](eyes/parameters.py) und [Iris-/Kontur-Bedienung](eyes/README.md)
- [Ohren](ears/parameters.py)
- [Bisherige Aufrufe, Ausgaben und Grenzen](README.md)

In diesem ersten Schritt wurden Klassen und Parameter im Quellcode geprüft
und die gewünschte Operationsliste erstellt. Es wurden keine neuen Warps
implementiert und keine Bildläufe zur Wirkungsprüfung durchgeführt.
