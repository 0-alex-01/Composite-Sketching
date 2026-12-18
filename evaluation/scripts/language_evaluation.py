"""Language-only evaluation. No claim about execution or visual target attainment."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.integrated_prototype.language import GermanInterpreter,LocalQwenActions,VERSION
from evaluation.scripts.language_diagnostics import score_case,summary as diagnostic_summary,print_diagnostics


def run(backend,cases_path,output,engine=None,*,make_plots=True,purpose='benchmark'):
    cases=json.loads(cases_path.read_text(encoding='utf-8'))
    from src.face_actions.contract import PROMPT_VERSION
    report=dict(backend=backend,interpreter_version=VERSION if backend=='rules' else PROMPT_VERSION,cases_sha256=hashlib.sha256(cases_path.read_bytes()).hexdigest(),
                purpose=purpose,scope='Language interpretation only; no image execution or visual quality',results=[])
    output.mkdir(parents=True,exist_ok=True)
    if engine is not None:report['model_metadata']=getattr(engine,'metadata',{})
    elif backend=='rules':engine=GermanInterpreter()
    else:
        from src.integrated_prototype.resources import require_ram
        from src.llm_edit.local_model import DEFAULT_MODEL,STRONG_MODEL
        try:require_ram(1_800_000_000 if backend=='qwen-small' else 3_800_000_000,backend)
        except ValueError as error:
            report.update(status='blocked',reason=str(error));(output/(backend+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(report['reason']);return report
        engine=LocalQwenActions(DEFAULT_MODEL if backend=='qwen-small' else STRONG_MODEL)
    payload=getattr(engine,'payload',{})
    report['inference_integrity']={key:payload.get('integrity',{}).get(key) for key in ('system_prompt','schema','contract_source')}
    for case in cases:
        row=score_case(engine,case,rules=backend=='rules');report['results'].append(row)
        (output/(backend+'-partial.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        if row.get('failure_kind') in ('cuda_oom','attention_backend_error'):
            print(backend,': technische Inferenz gescheitert; keine weiteren gleichen Fehlversuche.',flush=True)
            break
        if len(report['results'])%10==0:print(backend,len(report['results']),'/',len(cases),flush=True)
    groups=defaultdict(list)
    for row in report['results']:groups[(row['split'],row['category'])].append(row)
    report['summary']=[dict(split=split,category=category,count=len(rows),passed=sum(r['passed'] for r in rows),
        undesired_edits=sum(r.get('undesired_edit',False) for r in rows),mean_seconds=sum(r['seconds'] for r in rows)/len(rows))
        for (split,category),rows in groups.items()]
    report.update(diagnostic_summary(report['results']))
    fatal=next((r['failure_kind'] for r in report['results'] if r.get('failure_kind') in ('cuda_oom','attention_backend_error')),None)
    report.update(status='aborted_'+fatal if fatal else 'completed' if not report['invalid_outputs'] else 'completed_with_errors',
        complete=report['evaluated']==len(cases),
        total=len(cases),passed=sum(r['passed'] for r in report['results']))
    print_diagnostics(report)
    (output/(backend+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    with (output/(backend+'-categories.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['split','category','count','passed','undesired_edits','mean_seconds']);writer.writeheader();writer.writerows(report['summary'])
    if not make_plots or fatal:return report
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary=report['summary'];fig,axis=plt.subplots(figsize=(12,7),layout='constrained')
    splits={'held_out':'zurückgehalten','development':'Entwicklung','known_regression':'bekannte Regression'}
    labels=[r['category']+' ('+splits.get(r['split'],r['split'])+')' for r in summary]
    axis.barh(labels,[100*r['passed']/r['count'] for r in summary],color=['#6847d9' if r['split']=='held_out' else '#8d9db3' for r in summary])
    axis.set_xlim(0,100);axis.set_xlabel('Vollständige semantische Übereinstimmung (%)');axis.set_title('Deutsche Auftragsinterpretation · '+backend+' (keine Bildausführung)')
    for ext in ('.png','.pdf'):fig.savefig(output/(backend+ext),dpi=220,bbox_inches='tight')
    plt.close(fig)
    # Separate actual region/decision categories; do not turn missing outputs
    # into correct classifications or mix historical model datasets here.
    def label(value):
        if isinstance(value,dict):return value['region']
        return '.'.join(value) if isinstance(value,list) else 'invalid_output'
    labels=sorted({label(row[key]) for row in report['results'] for key in ('expected','actual') if key in row})
    import numpy as np
    confusion=np.zeros((len(labels),len(labels)),dtype=int)
    for row in report['results']:
        truth,predicted=label(row['expected']),label(row.get('actual'))
        if predicted not in labels:labels.append(predicted);confusion=np.pad(confusion,((0,1),(0,1)))
        confusion[labels.index(truth),labels.index(predicted)]+=1
    fig,ax=plt.subplots(figsize=(11,10),layout='constrained');plot=ax.imshow(confusion,cmap='Purples')
    translations={'nose':'Nase','eyes':'Augen','eyebrows':'Augenbrauen','lips':'Lippen','upper_lip':'Oberlippe','lower_lip':'Unterlippe',
        'mouth':'Mund','ears':'Ohren','face':'Gesicht','hair':'Haare','beard':'Bart','iris':'Iris','skin':'Haut',
        'clarify.ambiguous':'Rückfrage: unklar','clarify.ambiguous_side':'Rückfrage: Seite','clarify.multiple_changes':'Rückfrage: mehrere Wünsche',
        'clarify.unsupported':'Rückfrage: nicht unterstützt','noop.no_change':'Keine Änderung','invalid_output':'Ungültige Ausgabe'}
    display=[translations.get(label,label) for label in labels]
    ax.set_xticks(range(len(labels)),display,rotation=70,ha='right',fontsize=8)
    ax.set_yticks(range(len(labels)),display,fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if confusion[i,j]:ax.text(j,i,str(confusion[i,j]),ha='center',va='center',color='white' if confusion[i,j]>confusion.max()/2 else 'black',fontsize=9)
    ax.set_xlabel('Interpretierte Region / Entscheidung');ax.set_ylabel('Sollregion / Entscheidung')
    ax.set_title('Konfusionsmatrix · '+backend+' · projektinterne Fälle');fig.colorbar(plot,ax=ax,label='Anzahl Fälle')
    for ext in ('.png','.pdf'):fig.savefig(output/(backend+'-confusion'+ext),dpi=220,bbox_inches='tight')
    plt.close(fig)
    (output/(backend+'-confusion.json')).write_text(json.dumps(dict(labels=labels,counts=confusion.tolist()),indent=2),encoding='utf-8')
    print(backend,report['passed'],'/',report['total']);return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--backend',choices=['rules','qwen-small','qwen-strong'],default='rules')
    parser.add_argument('--cases',type=Path,default=ROOT/'evaluation/datasets/language_cases_v13.json')
    parser.add_argument('--output',type=Path,default=ROOT/'evaluation/results/language');args=parser.parse_args();run(args.backend,args.cases,args.output)


if __name__=='__main__':main()
