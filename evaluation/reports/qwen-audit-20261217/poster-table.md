| Modell | Exakt richtig | Inhaltlich falsch | Ungültige Antworten | Technische Abbrüche | Status |
|---|---:|---:|---:|---:|---|
| Qwen2.5-1.5B-Instruct | 1/116 | 23 | 92 | 0 | Vollständig, mit ungültigen Ausgaben |
| Qwen3-4B-Instruct-2507 | 11/116 | 11 | 94 | 0 | Vollständig, mit ungültigen Ausgaben |
| Qwen3-14B | nicht messbar / unvollständig | 0 | 0 | 116 | GPU-Speicher erschöpft – nicht messbar |

116 Fallinstanzen, 115 unterschiedliche Modellrequests; Aufteilung: {'known_regression': 104, 'development': 12}. Projektinterner Sprachtest mit bekannten Regressions- und Entwicklungsfällen. Exakt korrekt bedeutet vollständige Übereinstimmung des Auftrags. Ungültige Ausgaben zählen als Fehler. Kein unabhängiger Testdatensatz; keine Bildqualitätsmessung.
Die fünf vorgeschalteten Kontrollfälle zählen nicht zusätzlich in die Poster-Quote. Antwortzeit: Median der gültigen Aufträge nach den Kontrollfällen, ohne Gewichtsdownload und Modellladen. Schraffur kennzeichnet ungültige Antworten; Punktmuster fehlende Antworten/technische Abbrüche, keine statistische Unsicherheit.
UNVOLLSTÄNDIG: Mindestens ein Modell hat nicht für alle Fälle eine Antwort geliefert. Technische Abbrüche ohne Antwort sind keine 0-%-Erfolgsquote.
Keine gesicherte semantische Rangfolge aus diesem Lauf; Status, Fehler und Protokoll prüfen.
