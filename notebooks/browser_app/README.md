# Colab als Textdienst für die Browseroberfläche

1. [browser_llm_service.ipynb](browser_llm_service.ipynb) in Colab hochladen.
2. GPU wählen, **Alle ausführen**. Der erste Modell-Download ist groß; warten,
   bis Dienst-Adresse und Verbindungscode erscheinen.
3. Lokal im Projekt starten:

   ```powershell
   .venv/Scripts/python.exe -m src.browser_app
   ```

4. Auf der Textseite **Colab verbinden** öffnen, Adresse und Code eintragen.
5. Bild lokal auswählen und Textanweisungen testen. Original, Ergebnis und
   Differenz erscheinen nebeneinander. Die manuelle Seite braucht kein Colab.

Aktuell verwendet der Dienst `dialogue-v1-image-sides`. Alte Notebook-Dienste
werden abgewiesen. Nach einem Update den lokalen Server neu starten und dieses
Notebook verwenden. Der neue Dialog behält Rückfragen („Bildrechts“, „Vertikal“)
und die letzte erfolgreiche Änderung („Noch etwas schmaler“). Weitere Wünsche
bearbeiten das aktuelle Ergebnis. Undo, Zurücksetzen und Abbrechen liegen lokal
und benötigen keinen Modellaufruf.

Colab bleibt während der Texttests geöffnet. Nur Text wird über den temporären
Cloudflare-Tunnel übertragen; Bilder und Warping bleiben lokal. Den Code nicht
weitergeben. Das Notebook benötigt keinen Bild- oder zusätzlichen ZIP-Upload.

Einrichtung, Architektur, Grenzen und tatsächlicher Teststand:
[Browser-Anleitung](../../src/browser_app/README.md).
