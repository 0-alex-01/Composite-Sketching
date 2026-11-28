# Hilfe bei der Bearbeitung eines Phantombildes

Stand: 28. November 2026, Branch `ui`. Produktivprompt
`dialogue-v3.2-capabilities`, Laufzeitprotokoll `face-dialogue-v3.2`.

## Verhalten und Begründung

Fragen wie „Was kann ich ändern?“, „Welche Möglichkeiten habe ich bei der
Nase?“ oder „Gib mir Beispiele für die Bearbeitung“ sollen eine hilfreiche
Antwort auslösen. Sie dürfen keine Beispieländerung ausführen. Eine konkrete
Bitte wie „Kannst du die Nase etwas schmaler machen?“ bleibt eine Bearbeitung.

Das vorhandene Qwen3-14B erkennt die Absicht mit einer zusätzlichen Aktion:

```json
{
  "action": "help.capabilities",
  "intensity": "small",
  "selection": "all",
  "question": "none",
  "clarification": null
}
```

Die Antwort formuliert die Anwendung aus dem tatsächlichen Reglerkatalog
(`assistance.py`, `catalog.py`). Dadurch kann das Sprachmodell keine erfundenen
Regler oder nicht vorhandene Bildbearbeitungsfunktionen versprechen. Ein neues
Modell oder Training ist dafür nicht nötig. Die festgelegten Werte im Hilfe-JSON
sind Vertragsfelder und werden niemals in Warping-Parameter übersetzt.

Die Übersicht nennt die automatisch unterstützten Bereiche und einige ihrer
wichtigsten Regler: Nase, Augen, Augenbrauen, Lippen, Oberlippe, Unterlippe und
Mund. Eine gezielte Frage nennt alle Katalogregler des jeweiligen Bereichs.
Beispiele, Intensitäten, Bildseiten und schrittweises Weiterbearbeiten werden
erklärt. Farben und Hautstruktur sowie das separate Öffnen einer einzelnen
Unterlippenhälfte werden ausdrücklich nicht als verfügbar dargestellt.

Bereits erkannte Bereiche begrenzen die Übersicht, sofern die zugehörigen
Annotationen für den aktuellen Bildstand vorliegen. Ansonsten erklärt sie die
allgemeinen Möglichkeiten mit Hinweis auf die nötige Gesichtserkennung. Die
Hilfe selbst führt keine Gesichtserkennung durch und beurteilt weder das
Aussehen noch die Identität oder die Ähnlichkeit einer Person.

## Bedienung und Gesprächszustand

Der neue Button **Was kann ich ändern?** zeigt die Übersicht auch ohne Bild oder
Colab-Verbindung. Ohne Bild verwendet er `GET /api/help`. Mit Bild wird `/help`
als Sitzungsnachricht verarbeitet; `/hilfe` ist ebenfalls verfügbar. Diese
Abkürzungen benötigen keinen Modellaufruf. Frei formulierte Fragen laufen
weiterhin über das verbundene LLM und benötigen in der Browseroberfläche wie
andere Nachrichten ein ausgewähltes Bild.

Hilfe erscheint im Gespräch und im Inspector, verändert aber keine Pixel,
Bildrevision, Undo-Version oder vorhandene Ergebnisdatei. Der letzte Download
bleibt verfügbar. Eine offene Rückfrage wird einschließlich ihres ursprünglichen
Wunsches erhalten, auch wenn die Hilfe einen anderen Bereich betrifft. Die
letzte erfolgreiche Bearbeitungsabsicht bleibt bestehen: Nach einer Nasenänderung
und einer Hilfeanfrage setzt „noch etwas mehr“ die Nasenänderung fort.

Die Hilfe ist eine eigene validierte Antwortart. Sie wird nicht an `execute`
übergeben. Der Anweisungsimport weist Hilfe-JSON als Warping-Auftrag zurück.
Der eingefrorene Vergleichsvertrag `semantic-v1` bleibt unverändert.

## Aktualisieren und prüfen

Den lokalen Server neu starten und die Browserseite neu laden. Für natürlich
formulierte Hilfefragen das aktualisierte
[`browser_llm_service.ipynb`](../../notebooks/browser_app/browser_llm_service.ipynb)
in Colab ausführen und neu verbinden. Der Notebook-Code kann bereits geladene
kompatible Gewichte weiterverwenden; alte Dienste werden durch die Versionsprüfung
abgewiesen. Beide eigenständigen Notebook-Bundles enthalten den neuen Hilfekern.

Automatisiert geprüft: **82 Tests bestanden**, davon sechs neue Hilfetests für
Vertrag, Katalogbegrenzung, Hilfe ohne Bild/Modell, unveränderte Ergebnisse und
Downloads, Fortsetzung nach Hilfe, erhaltene Rückfragen sowie HTTP ohne Verbindung.
Die vorhandenen 76 Tests bleiben erfolgreich. Die Inferenz ist in diesen Tests
kontrolliert ersetzt; sie messen keine echte Modellqualität.

```powershell
.venv/Scripts/python.exe -m unittest tests.test_assistance tests.test_dialogue tests.test_browser_app tests.test_edit_demo tests.test_instruction_bridge tests.test_llm_edit tests.test_semantic_llm
```

Zusätzlich wird die echte `lm-format-enforcer`-Grammatik lokal ohne GPU geprüft:
gültige Hilfe bleibt auch bei eingegrenztem Ziel verfügbar; widersprüchliche
Hilfe mit Bildseite, Intensität oder Rückfragetext wird abgewiesen.

Ein Headless-Edge-Lauf prüfte den Hilfebutton ohne Bild und Verbindung, danach
mit hochgeladenem Bild ohne Verbindung sowie Bearbeitung → gezielte Hilfe →
„noch etwas mehr“. Keine JavaScript-Fehler. HTTP, Oberfläche und synthetisches
Warping liefen tatsächlich; Gesichtserkennung und Modellklassifikation waren
in diesem Hilfetest kontrolliert ersetzt. Temporäre Prüfskripte liegen nur im
Cache, es wurden keine weiteren Anwendungsabhängigkeiten installiert.

Das Dienst-Notebook behält die bisherigen 13 Dialogprüfungen unverändert bei
und ergänzt eine getrennte **Hilfeprüfung mit drei tatsächlichen Modellanfragen**:
allgemeine Hilfe, Hilfe zur Nase und eine konkrete Bearbeitungsbitte als Gegenfall.
Rohantworten und Sollwerte stehen unter `assistance_check` im Arbeitsspeicher.
Für diese neue Version liegt lokal kein echter GPU-Lauf vor. Der historische
9/13-Wert des v3-Laufs ist kein Ergebnis dieser Erweiterung.
