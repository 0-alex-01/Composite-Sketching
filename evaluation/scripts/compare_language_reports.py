"""Combine genuine same-case reports into tables/plots without filling missing runs."""
import argparse
import csv
import json
from pathlib import Path


def compare(paths,output):
    reports=[json.loads(Path(path).read_text(encoding='utf-8')) for path in paths]
    hashes={report['cases_sha256'] for report in reports}
    if len(hashes)!=1:raise ValueError('Nur Berichte mit identischem Fall-SHA direkt vergleichen.')
    rows=[]
    for report in reports:
        results=report.get('results',[])
        if not results:continue
        fields={}
        for result in results:
            for name,correct in result.get('fields',{}).items():fields.setdefault(name,[]).append(correct)
        rows.append(dict(model=report['backend'],version=report['interpreter_version'],count=len(results),
            exact=sum(row.get('passed',False) for row in results),schema_valid=sum(row.get('schema_valid',False) for row in results),
            undesired_edits=sum(row.get('undesired_edit',False) for row in results),
            mean_seconds=sum(row['seconds'] for row in results)/len(results),
            field_agreement={name:sum(values)/len(values) for name,values in fields.items()}))
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    (output/'comparison.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    if not rows:return rows
    with (output/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['| Modell | Vertrag | Fälle | Exakt korrekt | Schema gültig | Unerwünschte Bearbeitungen | Sekunden/Fall |',
           '|---|---|---:|---:|---:|---:|---:|']
    lines += [f'| {r["model"]} | {r["version"]} | {r["count"]} | {r["exact"]} | {r["schema_valid"]} | {r["undesired_edits"]} | {r["mean_seconds"]:.3f} |' for r in rows]
    lines += ['','Identische textuelle Fälle; bekannte Regression/Entwicklung separat in den Einzelberichten. Keine Bildqualitätsmessung.']
    (output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    names=[r['model'] for r in rows]
    axes[0].bar(names,[r['exact']/r['count'] for r in rows],color='#7755aa');axes[0].set_ylim(0,1)
    axes[0].set_ylabel('Anteil exakt korrekt');axes[0].set_title('Sprachinterpretation · gleiche Fälle')
    axes[1].bar(names,[r['mean_seconds'] for r in rows],color='#4b8c90');axes[1].set_ylabel('Sekunden pro Fall');axes[1].set_title('Gemessene Laufzeit')
    for ax in axes:ax.tick_params(axis='x',rotation=20)
    for ext in ('.png','.pdf'):fig.savefig(output/('comparison'+ext),dpi=250,bbox_inches='tight')
    plt.close(fig)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('reports',nargs='+',type=Path)
    parser.add_argument('--output',type=Path,default=Path('evaluation/results/language/comparison'))
    args=parser.parse_args();compare(args.reports,args.output)


if __name__=='__main__':main()
