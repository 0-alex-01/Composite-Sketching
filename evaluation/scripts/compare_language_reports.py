"""Combine genuine same-case reports into tables/plots without filling missing runs."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from evaluation.scripts.language_diagnostics import summary


def compare(paths,output,*,make_plots=True):
    reports=[json.loads(Path(path).read_text(encoding='utf-8')) for path in paths]
    hashes={report['cases_sha256'] for report in reports}
    if len(hashes)!=1:raise ValueError('Nur Berichte mit identischem Fall-SHA direkt vergleichen.')
    if len({r.get('interpreter_version') for r in reports})!=1:raise ValueError('Unterschiedliche Prompt-/Vertragsfassungen nicht direkt vergleichen.')
    selections={tuple(row.get('id') for row in r.get('results',[])) for r in reports if r.get('results')}
    if len(selections)>1:raise ValueError('Berichte enthalten unterschiedliche ausgeführte Fälle; Teilberichte nicht mit Vollberichten vergleichen.')
    integrity=[r.get('inference_integrity',{}) for r in reports]
    keys=('system_prompt','schema','contract_source')
    verified=all(all(values.get(key) for key in keys) for values in integrity)
    if any(len({values[key] for values in integrity if values.get(key)})>1 for key in keys):
        raise ValueError('Systemprompt, Schema oder Validator unterscheiden sich zwischen den Läufen.')
    rows=[]
    for report in reports:
        results=report.get('results',[])
        if not results:continue
        fields={}
        for result in results:
            for name,correct in result.get('fields',{}).items():fields.setdefault(name,[]).append(correct)
        counts=summary(results)
        measured=counts['evaluated']
        exact_rate=sum(r.get('passed',False) for r in results)/measured if measured and not counts['runtime_failures'] and len(results)==report.get('total',len(results)) else None
        rows.append(dict(model=report['backend'],version=report['interpreter_version'],count=len(results),
            evaluated=measured,exact_rate=exact_rate,runtime_failures=counts['runtime_failures'],
            exact=sum(row.get('passed',False) for row in results),schema_valid=sum(row.get('schema_valid',False) for row in results),
            undesired_edits=sum(row.get('undesired_edit',False) for row in results),
            mean_seconds=sum(row['seconds'] for row in results)/len(results),
            invalid_outputs=counts['invalid_outputs'],semantic_errors=counts['semantic_errors'],
            inference_errors=counts['inference_errors'],failure_counts=counts['failure_counts'],
            median_valid_seconds=counts['median_valid_seconds'],
            status='Technisch gescheitert – keine Qualitätsquote' if counts['runtime_failures'] else 'Keine gültige Ausgabe – Diagnose erforderlich' if not any(r.get('schema_valid') for r in results)
                else 'Ausgaben vorhanden; Fehler separat prüfen',
            inference_integrity_verified=verified,
            field_agreement={name:sum(values)/len(values) for name,values in fields.items()}))
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    (output/'comparison.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    if not rows:return rows
    with (output/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['| Modell | Vertrag | Fälle | Exakt korrekt | Schema gültig | Ungültige Ausgaben/Fehler | Inhaltlich abweichend | Sekunden/Fall (inkl. Fehler) | Status |',
           '|---|---|---:|---:|---:|---:|---:|---:|---|']
    lines += [f'| {r["model"]} | {r["version"]} | {r["count"]} | {r["exact"] if r["exact_rate"] is not None else "nicht messbar"} | {r["schema_valid"]} | {r["invalid_outputs"]} | {r["semantic_errors"]} | {r["mean_seconds"]:.3f} | {r["status"]} |' for r in rows]
    lines += ['','Identische textuelle Fälle; bekannte Regression/Entwicklung separat in den Einzelberichten. Keine Bildqualitätsmessung.']
    lines += ['Ungültige Modellantworten zählen als Fehler. Technische Abbrüche ohne Antwort erlauben keine vollständige Qualitätsquote; sie bleiben getrennt sichtbar.']
    if not verified:lines.append('Gemeinsamer Systemprompt/Schema/Validator nicht für alle Berichte durch Hashes belegt; vorhandene alte Berichte behalten diese Einschränkung.')
    (output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if not make_plots:return rows
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    names=[r['model'] for r in rows]
    bars=axes[0].bar(names,[r['exact_rate'] if r['exact_rate'] is not None else float('nan') for r in rows],color='#7755aa');axes[0].set_ylim(0,1)
    for bar,row in zip(bars,rows):
        if not row['schema_valid'] or row['exact_rate'] is None:
            bar.set_hatch('///');axes[0].text(bar.get_x()+bar.get_width()/2,.03,'technisch gescheitert' if row['runtime_failures'] else 'keine gültige\nAusgabe',ha='center',fontsize=8)
    axes[0].set_ylabel('Anteil exakt korrekt');axes[0].set_title('Sprachinterpretation · gleiche Fälle')
    axes[1].bar(names,[r['median_valid_seconds'] if r['median_valid_seconds'] is not None else float('nan') for r in rows],color='#4b8c90')
    for index,row in enumerate(rows):
        if row['median_valid_seconds'] is None:axes[1].text(index,.03,'keine gültige\nAusgabe',ha='center',transform=axes[1].get_xaxis_transform(),fontsize=8)
    axes[1].set_ylabel('Median Sekunden pro gültigem Auftrag');axes[1].set_title('Laufzeit bei gültiger Ausgabe')
    for ax in axes:ax.tick_params(axis='x',rotation=20)
    for ext in ('.png','.pdf'):fig.savefig(output/('comparison'+ext),dpi=250,bbox_inches='tight')
    plt.close(fig)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('reports',nargs='+',type=Path)
    parser.add_argument('--output',type=Path,default=Path('evaluation/results/language/comparison'))
    args=parser.parse_args();compare(args.reports,args.output)


if __name__=='__main__':main()
