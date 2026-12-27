"""Build a small standalone Colab check without changing benchmark source hashes."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def build():
    cells=[]
    def add(kind,text):
        cell=dict(cell_type=kind,metadata={},source=text.splitlines(keepends=True))
        if kind=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('markdown','# T4: FP16 und BF16 prüfen\n\n'
        'In Colab eine GPU-Laufzeit wählen und alle Zellen ausführen. Kein Drive, HF-Token, Gewichtsdownload oder Bildmodell nötig. '
        'BF16 und FP16 sind unterschiedliche 16-Bit-Zahlenformate. Dieser Test prüft native BF16-Unterstützung und misst kleine '
        'Matrixmultiplikationen auf derselben GPU. Er ändert keine Modellkonfiguration und ersetzt keinen FLUX-Vergleich. '
        'Die vorhandene Torch-Version bleibt erhalten. Der Bericht hält GPU, Torch, CUDA und Messbedingungen fest.')
    source=(ROOT/'check_t4_precision.py').read_text(encoding='utf-8')
    add('code',f"diagnostic_namespace={{'__name__':'t4_precision_diagnostic'}}\nexec({source!r},diagnostic_namespace)\n")
    add('code',"import json\nfrom pathlib import Path\n"
        "report=diagnostic_namespace['run']()\nprint(json.dumps(report,ensure_ascii=False,indent=2))\n"
        "report_path=diagnostic_namespace['save_report'](report,Path('/content/t4-precision-report.json'))\n"
        "from google.colab import files\nfiles.download(str(report_path))\n")
    add('markdown','## Bericht lesen\n\n'
        '- `bf16_native=false`: Die GPU besitzt nach der Abfrage keine native BF16-Unterstützung.\n'
        '- `bf16_default_query=true` und `bf16_native=false`: Die bisherige automatische Auswahl kann BF16 einschließlich Emulation wählen.\n'
        '- `bf16_to_fp16_gpu_time_ratio`: Verhältnis der gemessenen BF16- zu FP16-Zeit; über 1 bedeutet hier langsamer.\n'
        '- Diese Zahlen gelten für synthetische Matrixmultiplikation. Ein anderes Zahlenformat kann FLUX-Stabilität oder Bildqualität beeinflussen. '
        'Deshalb wird das Bildmodell hier nicht automatisch umgestellt.\n\n'
        'Die heruntergeladene `t4-precision-report.json` enthält die nötigen Angaben für die Auswertung; keine Tokens oder privaten Bilder.')
    return dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(accelerator='GPU',
        kernelspec=dict(name='python3',display_name='Python 3'),language_info=dict(name='python'),colab=dict(name='t4_precision_check_colab.ipynb')))


def main():
    path=ROOT/'t4_precision_check_colab.ipynb';path.write_text(json.dumps(build(),ensure_ascii=False,indent=1)+'\n',encoding='utf-8');print(path)


if __name__=='__main__':main()
