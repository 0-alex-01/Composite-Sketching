# Interaktiven Prototyp in Colab starten

1. [interactive_edit.ipynb](interactive_edit.ipynb) in
   [Google Colab](https://colab.research.google.com/) hochladen.
2. Unter **Laufzeit → Laufzeittyp ändern** eine GPU wählen, möglichst T4
   mit 16 GB VRAM oder größer.
3. **Alle ausführen** wählen und warten, bis die Oberfläche erscheint.
4. Im nativen Colab-Dateiupload ein Bild auswählen und die Übertragung abwarten.
   Danach erscheint die Oberfläche mit Vorschau und aktivem Button:
   eine Änderung eingeben und **Änderung anwenden** drücken.
5. Mit **Ergebnis herunterladen** das letzte erfolgreiche Ergebnis sichern.

Das Modell wird einmal geladen und für weitere Wünsche wiederverwendet.
Es ist kein JSON-Transfer zwischen Laptop und Colab mehr nötig. Das ausgewählte
Bild wird für diese Demo in Colab verarbeitet; jede Anweisung bezieht sich auf
das Original. Automatisch unterstützt sind Nase, Augen, Augenbrauen, Lippen
und Mund einschließlich Ober-/Unterlippe.

Architektur, Begründungen, Einschränkungen und tatsächliche Tests stehen in
[src/edit_demo/README.md](../../src/edit_demo/README.md).

Der vollständige neue GPU-/Browser-Ablauf muss noch in deiner Colab-Sitzung
ausprobiert werden. Die lokale Session, Widgets und das eigenständige
Quellpaket sind geprüft; es wird keine neue Modell-Erfolgsquote behauptet.
