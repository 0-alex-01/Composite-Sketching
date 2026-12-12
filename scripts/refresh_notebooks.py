"""Refresh versioned source snapshots and capability docs after code changes."""
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def capability_matrix():
    from src.face_actions.contract import warp_keys,LEVELS,HAIRSTYLES,STYLES,PALETTES
    from src.llm_edit.catalog import CATALOG,TITLES
    rows=[]
    for region,operation in warp_keys():
        op=CATALOG[(region,operation)]
        requires='MediaPipe'
        if region=='ears':requires='MediaPipe + FACER; sichtbare segmentierte Ohrkonturen und Sichtprüfung'
        if region=='face' and operation.startswith('forehead'):requires='MediaPipe + FACER; sichtbarer Haar-/Hautübergang'
        rows.append(dict(region=region,title=TITLES[region],operation=operation,label=op.label,
            method='warp',levels='/'.join(LEVELS),requirements=requires,
            implementation='integrated',test_scope='Verträge/Geometrie automatisiert; neue fotografische Abnahme separat',
            limitation='Lokale 2D-Geometrie; keine neue 3D-Struktur' if region in ('face','ears') else 'Abhängig von erkannten Konturen und lokalem Spielraum'))
    for region in ('hair','beard','iris','skin'):
        for operation in (('brightness',) if region=='skin' else ('recolor','brightness')):
            rows.append(dict(region=region,title=region,operation=operation,label=operation,method='color',levels='/'.join(LEVELS),
                requirements='Geprüfte Segmentierungs-/Landmarkenmaske',implementation='integrated',test_scope='Automatisierte Verträge; fotografische Maskenabnahme separat',limitation='Keine Geometrie-/Texturänderung'))
    for region,styles in (('beard',STYLES),('hair',HAIRSTYLES)):
        for style in styles:
            rows.append(dict(region=region,title=region,operation='restyle' if region=='hair' else 'add',label=style,
                method='SDXL inpainting',levels='/'.join(LEVELS),requirements='CUDA + SDXL + geprüfte Maske + menschliche Wahl aus 3/5 Seeds',
                implementation='integrated',test_scope='Verträge/Seedwahl automatisiert; echte Diffusion durch Nutzer in Colab offen',
                limitation='Modellqualität offen; Haare nur in freigegebener Unterstützung, keine beliebigen Frisuren'))
    for style in ('full_beard','moustache','beard_only'):
        rows.append(dict(region='beard',title='Bart',operation='remove',label=style,method='SDXL inpainting',levels='small (vollständige Entfernung im geprüften Bereich)',
            requirements='CUDA + SDXL + geprüfte Bartmaske',implementation='integrated',test_scope='Echte neue Diffusionsabnahme in Colab offen',limitation='Keine Garantie für perfekte Hautrekonstruktion'))
    path=ROOT/'docs/CAPABILITIES.csv'
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(path,len(rows),'Fähigkeiten')


def main():
    from src.face_actions.contract import schema
    (ROOT/'src/face_actions/action.schema.json').write_text(json.dumps(schema(),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    capability_matrix()
    from evaluation.scripts.build_cases import main as cases
    from src.llm_edit.prepare_colab import main as legacy_language
    from src.face_actions.prepare_colab import main as actions
    from src.face_retrieval.prepare_colab import main as legacy_retrieval
    from src.integrated_prototype.prepare_colab import main as services
    from src.integrated_prototype.final_colab import main as full_studio
    from src.data_pipeline.prepare_colab import main as import_search
    from evaluation.scripts.build_notebooks import main as evaluation
    for refresh in (cases,legacy_language,actions,legacy_retrieval,services,full_studio,import_search,evaluation):refresh()


if __name__=='__main__':main()
