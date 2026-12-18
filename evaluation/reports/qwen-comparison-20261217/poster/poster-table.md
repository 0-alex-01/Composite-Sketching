| Modell | Exakt richtig | Inhaltlich falsch | Ungültige Antworten | Technische Abbrüche | Status |
|---|---:|---:|---:|---:|---|
| Qwen2.5-1.5B-Instruct | 6/116 | 110 | 0 | 0 | Vollständig |
| Qwen3-4B-Instruct-2507 | 71/116 | 45 | 0 | 0 | Vollständig |
| Qwen3-14B | 79/116 | 37 | 0 | 0 | Vollständig |

116 Fallinstanzen, 115 unterschiedliche Modellrequests; Aufteilung: {'known_regression': 104, 'development': 12}. Projektinterner Sprachtest mit bekannten Regressions- und Entwicklungsfällen. Exakt korrekt bedeutet vollständige Übereinstimmung des Auftrags. Ungültige Ausgaben zählen als Fehler. Kein unabhängiger Testdatensatz; keine Bildqualitätsmessung.
Die fünf vorgeschalteten Kontrollfälle zählen nicht zusätzlich in die Poster-Quote. Antwortzeit: Median der gültigen Aufträge nach den Kontrollfällen, ohne Gewichtsdownload und Modellladen. Schraffur kennzeichnet ungültige Antworten; Punktmuster fehlende Antworten/technische Abbrüche, keine statistische Unsicherheit.
