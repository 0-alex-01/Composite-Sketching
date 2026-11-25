# Interaktiven Prototyp in Colab starten

1. [interactive_edit.ipynb](interactive_edit.ipynb) in
   [Google Colab](https://colab.research.google.com/) hochladen.
2. Unter **Laufzeit → Laufzeittyp ändern** eine GPU wählen, möglichst T4
   mit 16 GB VRAM oder größer.
3. **Alle ausführen** wählen. Der erste Modell-Download und das Laden dauern länger.
4. Im nativen Colab-Dateiupload ein Bild auswählen und die Übertragung abwarten.
   Danach erscheint die Oberfläche mit Vorschau und aktivem Button.
5. Der folgende **Direkttest ohne Widget-Button** läuft automatisch mit
   „Oberlippe vertikal deutlich schmaler.“ Phasen, Laufzeiten und Ergebnis
   erscheinen direkt unter der Zelle und in der rechten Ergebnisvorschau;
   Fehler werden mit Traceback ausgegeben.
6. Die Zelle **Gespeichertes Ergebnis anzeigen und herunterladen** zeigt das
   Bild erneut an und lädt die **Ergebnis-ZIP** mit `result.png` herunter.
   Sie prüft außerdem, ob sich die Bildpixel vom Original unterscheiden.
   Anschließend wird automatisch eine **Diagnose-ZIP** heruntergeladen.
   Wenn etwas scheitert, diese ZIP zur Auswertung weitergeben. Sie enthält
   Textwünsche und technische Protokolle, keine Bilddateien.
7. Weitere Änderungen über **Änderung anwenden** testen. Mit **Ergebnis
   herunterladen** das letzte erfolgreiche Ergebnis sichern. Nach einem Fehler
   **Diagnose herunterladen** wählen oder die Diagnosezelle erneut ausführen.

Falls der Direkttest sehr lange läuft: letzte ausgegebene Phase beachten,
die Zellenausführung gegebenenfalls unterbrechen und die Diagnosezelle
ausführen. Bei blockiertem Download liegt die ZIP unter dem ausgegebenen Pfad
im Colab-Dateibereich. Das Modell muss zur Diagnose nicht neu geladen werden.

Das Modell wird einmal geladen und für weitere Wünsche wiederverwendet.
Es ist kein JSON-Transfer zwischen Laptop und Colab mehr nötig. Das ausgewählte
Bild wird für diese Demo in Colab verarbeitet; jede Anweisung bezieht sich auf
das aktuelle Ergebnis. Für unabhängige Versuche `/reset` senden. Rückfragen
können mit „Bildrechts“ bzw. „Vertikal“ beantwortet werden; `/undo` nimmt den
letzten Schritt zurück und `/cancel` verwirft den offenen Wunsch.
Automatisch unterstützt sind Nase, Augen, Augenbrauen, Lippen
und Mund einschließlich Ober-/Unterlippe.

Architektur, Begründungen, Einschränkungen und tatsächliche Tests stehen in
[src/edit_demo/README.md](../../src/edit_demo/README.md).

Der vollständige neue GPU-/Browser-Ablauf muss noch in deiner Colab-Sitzung
ausprobiert werden. Die lokale Session, Widgets und das eigenständige
Quellpaket sind geprüft; es wird keine neue Modell-Erfolgsquote behauptet.
