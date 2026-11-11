# FLUX.1 Kontext

`kontext_utils.py` stellt Loader und `FluxKontextEditor` bereit. Das Diagnose-
Notebook verwendet eine separat geladene NF4-Pipeline.

Aufbau, Modellwahl, Vergleich mit Fill, Seeds und Ausführung stehen in
[notebooks/flux_kontext/README.md](../../notebooks/flux_kontext/README.md).
Das Notebook liegt daneben als `flux_kontext_diagnostics.ipynb`.

Colab-Bundle erstellen:

```sh
uv run python -m src.kontext.prepare_colab_bundle
```
