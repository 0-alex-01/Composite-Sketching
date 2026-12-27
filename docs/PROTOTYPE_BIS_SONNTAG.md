# Verbindlicher Prototypumfang bis Sonntag, 6. Dezember 2026

Festlegung vom 1. Dezember. Branch `feature/appearance-validation-actions`,
`main` bleibt unangetastet. Ziel ist eine nachvollziehbare Demonstration mit
klaren Grenzen, nicht beliebige Bildmanipulation aus freiem Text.

## Kernumfang und Abnahme

| Funktion | Verbindliches Verhalten | Abnahme |
|---|---|---|
| Geometrie | bestehendes Warping von Nase, Augen, Brauen, Ober-/Unterlippe und Mund; drei begrenzte Intensitäten | Original/Ergebnis/Differenz und tatsächliche Regler prüfen; links/rechts aus Bildsicht |
| Farbe | Iris, Haare, vorhandener Bart färben; relative Helligkeit einschließlich Haut | lokale Ausführung; Masken-/Pixelschutz, sichtbare Parameter, Übernahme/Reset |
| Bart entfernen | ganzer Bart, nur Schnurrbart, Bart ohne Schnurrbart | erst erkannte oder manuell korrigierte Fläche, ausdrückliche Prüfung, dann SDXL |
| Bart ergänzen | Vollbart, Schnurrbart, Kinnbart ohne Schnurrbart, Dreitagebart, Bart ohne Schnurrbart | definierte Erstellungsflächen; manuelle Korrektur; echte GPU-Bildqualität vor Präsentation prüfen |
| Einzelne zusammengesetzte Eigenschaft | Farbe eines neu hinzuzufügenden Bartstils darf Teil eines einzigen Auftrags sein | z. B. blonder Schnurrbart = ein `inpaint/add`-Auftrag |
| Sprache | gemeinsames JSON für Warping, Farbe, Bart; Hilfe, Rückfrage, Negation, Mehrfachwunsch | späterer echter Qwen-Lauf: mindestens 18/20 festgelegte Fälle; keine Bearbeitung bei Kontrollfällen |
| Ausführungsgrenze | Schema, Reglerkombination, Palette und Bartstil prüfen; kein beliebiger Werkzeug-Fallback | fehlerhafte Aufträge erzeugen keinen Bildauftrag; Maske und Bildrevision müssen passen |
| Browservergleich | Original, Ergebnis, Differenz, Maskenvorschau, Auftrag und Parameter, Downloads | manuell und mit demselben JSON unabhängig von Qwen testbar |
| Iteration | Ergebnis ausdrücklich als Arbeitsbild übernehmen; Original wiederherstellen | neue Maske und Prüfung nach Bildwechsel; bestehender Warping-Dialog bleibt erhalten |
| GPU | getrennte Qwen-/SDXL-Dienste mit messbarem Speicherbedarf | alternativ nacheinander testen; keine zugesicherte Echtzeit auf einer T4 |

Der neue Appearance-Bereich führt Farb-/Bartaufträge aus. Er exportiert
Warping-Aufträge für die bestehende Warping-Anwendung/CLI. Ein gemeinsames
Dialoggedächtnis über alle Werkzeuge wird durch diese Vorbereitung noch nicht
behauptet. Die bestehenden Warping-Regler außerhalb der genannten automatisch
erkannten Merkmale bleiben über ihre bisherigen manuellen Annotationen verfügbar.

## Experimenteller Zusatzumfang

Frisuren per manuellem SDXL-Prompt und selbst geprüfter Maske bleiben testbar.
Automatisch perfekte Langhaar-Zielmasken, freie Frisuren aus dem neuen Textvertrag,
beliebige Bartstile, Altersänderung, Narben, Tattoos, Hauttextur, Metaphern und
mehrere unabhängige Änderungen pro Nachricht gehören nicht zur verbindlichen
Sprachabnahme. Unbekannte Wünsche müssen rückfragen bzw. als nicht unterstützt
behandelt werden, statt still nur einen Teil auszuführen.

## Stand nach dieser Vorbereitung

- Echte CPU-Modelle an positiven und negativen Bildern geprüft; `05555` bleibt
  ein falscher Bartkandidat, seine ungeprüfte Verwendung ist aber blockiert.
- Mindestens zwei echte Bartbilder bleiben maskierbar und nach Prüfung
  exportierbar. Fehlklassifizierte Kopfhaare werden zusätzlich anhand ihrer
  Gesichtsposition abgefangen. Haarvorschläge brauchen ebenfalls eine Prüfung.
- Gemeinsamer Vertrag, Werkzeugadapter, getrennte JSON-/Qwen-Browserprüfung und
  Notebook für echte Sprachtests implementiert.
- Automatisierte Softwareprüfungen und echter Browserlauf dienen der technischen
  Abnahme; sie ersetzen keine Sprach- oder Bildqualitätsmessung.
- **Noch offen, wie ausdrücklich gewünscht:** echter Qwen-Bericht mit mindestens
  18/20, gemessene GPU-Spitzenwerte und weitere reale SDXL-Bildvergleiche.

## Poster: belastbar zeigen

Ein geeignetes Beispiel zeigt die Kette **Text → validiertes JSON → konkrete
Werkzeugparameter → geprüfte Maske → Ergebnis und Differenz**. Dazu eine
geometrische Änderung, eine lokale Farbänderung und eine generative Bartänderung.
Mindestens eine echte Rückfrage und `05555` als Fehlklassifikation mit gesperrter
Ausführung zeigen die Grenzen des Systems.

Sprachquote und Laufzeiten erst mit tatsächlichem Qwen-/GPU-Bericht angeben.
Nicht aus Unit-Test-Ergebnissen eine Modellgüte ableiten. Die generative Ausgabe
ist eine plausible Änderung, kein Nachweis echter Gesichtseigenschaften.

Getrennte Anleitungen:
[Erkennung ohne Qwen](../src/appearance/DETECTION_REVIEW_2026-12-01.md),
[JSON und Sprachtest](../src/face_actions/README.md),
[GPU-Entscheidung](../src/face_actions/GPU_BETRIEB.md).
