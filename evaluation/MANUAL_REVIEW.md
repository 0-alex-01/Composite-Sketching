# Manuelle Bewertung

Die Bögen werden erst nach einer tatsächlichen Sichtprüfung ausgefüllt. Unausgefüllte Felder bleiben unbekannt. Pixeländerungen und Cosine-Similarity ersetzen keine menschliche Qualitätsbewertung.

## Bildbearbeitung: Skala 1–5

Jeweils getrennt bewerten: Anweisung erfüllt, Natürlichkeit, Erhalt anderer Merkmale, Artefaktfreiheit, Eignung als Phantombild. Für alle fünf Kriterien bedeutet ein höherer Wert ein besseres Ergebnis.

| Wert | Anker |
|---|---|
| 1 | Nicht erfüllt / sehr störende Abweichungen |
| 2 | Gering erfüllt / deutlich störende Abweichungen |
| 3 | Teilweise erfüllt / sichtbare, noch tolerierbare Probleme |
| 4 | Weitgehend erfüllt / geringe Probleme bei genauer Betrachtung |
| 5 | Überzeugend erfüllt / im betrachteten Ausschnitt keine störenden Probleme |

Ein unverändertes Bild kann bei Artefaktfreiheit gut abschneiden und zugleich bei Anweisungserfüllung schlecht. Die Kriterien daher nicht ohne Begründung zu einer einzigen Zahl mitteln.

```csv
image,task,method,seed,judge,instruction,naturalness,preservation,artifact_freedom,suitability,notes
05026.png,nose_shorter,warp,42,,,,,,,
```

## Retrieval: vier Attributurteile

`fulfilled`: erfüllt; `partial`: teilweise; `absent`: nicht erfüllt; `uncertain`: nicht zuverlässig beurteilbar. Für den Attributmittelwert werden 1 / 0,5 / 0 verwendet; `uncertain` wird ausgeschlossen und seine Häufigkeit separat angegeben. Fehlende Labels werden niemals zu `absent`.

`retrieval_evaluation.py` erstellt bei vorhandenen echten Indizes `blind-rating.html`. Modell und Rang sind dort verborgen; gleiche Anfrage/Bild-Paare werden modellübergreifend zusammengeführt. Der separate Schlüssel `blind-key.json` dient erst nach der Bewertung zur Zuordnung. Der Bogen speichert lokal per Download; er sendet nichts an einen Dienst.

Gesamtrelevanz für Ranking-Metriken: 0 irrelevant, 1 teilweise passend, 2 weitgehend passend, 3 vollständig passend. `relevance_template.json` kopieren und echte Bild-IDs bewerten. Precision@1/5 und Hit Rate@5 benötigen die entsprechenden vollständigen Top-k-Urteile. Konventionelles nDCG@5 wird nur bei vollständig beurteilter Galerie berechnet. Bei fehlenden Urteilen bleiben die Werte `null`.

## Referenzfallstudien

Referenzbild und Duplikate vor der Suche ausschließen. `reference_evaluation.py` nutzt Datei-SHA und einen konservativen dHash-Vergleich (Hamming-Abstand ≤2) für Ausschlussvorschläge; ähnliche Hashes sind keine Identitätsnachweise und sollen manuell geprüft werden. Der Encoder und der Editor erhalten keine Referenzpixel. Startwahl und Seed-Wahl erfolgen durch einen Menschen, nicht nach Referenzähnlichkeit. Drei Referenzen ergeben eine explorative Fallstudie, keine allgemeine Leistungsstudie.
