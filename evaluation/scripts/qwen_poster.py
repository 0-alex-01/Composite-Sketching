"""Poster exports from one frozen Qwen run; never invent missing model results."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from evaluation.scripts.language_diagnostics import model_input,summary

LABELS={'qwen2.5-1.5b':'Qwen2.5-1.5B-Instruct','qwen3-4b':'Qwen3-4B-Instruct-2507','qwen3-14b':'Qwen3-14B'}
COLORS={'qwen2.5-1.5b':'#2878C8','qwen3-4b':'#169B83','qwen3-14b':'#8A57C7'}
CAPTION=('Projektinterner Sprachtest mit bekannten Regressions- und Entwicklungsfällen. '
         'Exakt korrekt bedeutet vollständige Übereinstimmung des Auftrags. '
         'Ungültige Ausgaben zählen als Fehler. Kein unabhängiger Testdatensatz; keine Bildqualitätsmessung.')


def write_csv(path,rows,fields):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def counts(model,records,planned):
    values=summary(records);evaluated=values['evaluated'];correct=sum(bool(r.get('passed')) for r in records)
    complete=evaluated==planned
    return dict(model=model,label=LABELS[model],planned=planned,evaluated=evaluated,exact=correct,
        exact_rate=correct/planned if complete and planned else None,
        attempted=len(records),runtime_failures=values['runtime_failures'],
        valid=values['valid_outputs'],semantic_errors=values['semantic_errors'],invalid=values['invalid_responses'],
        missing=planned-evaluated,undesired_edits=sum(bool(r.get('undesired_edit')) for r in records),
        median_valid_seconds=values['median_valid_seconds'],complete=complete,
        status=('Technisch gescheitert – keine Qualitätsquote' if not evaluated and values['runtime_failures'] else
                'Nicht vollständig ausgewertet' if not complete else
                'Keine gültige Ausgabe – Ursache prüfen' if not values['valid_outputs'] else
                'Vollständig, mit ungültigen Ausgaben' if values['invalid_outputs'] else 'Vollständig'))


def export_poster(run_dir,*,make_plots=True):
    from evaluation.scripts.qwen_workflow import SUITES
    root=Path(run_dir);info=json.loads((root/'run-info.json').read_text(encoding='utf-8'))
    if not info.get('run_full'):raise ValueError('Eine Kurzdiagnose ist kein vollständiger Poster-Test.')
    payload=json.loads((root/'payload.json').read_text(encoding='utf-8'))
    profiles=info['profiles'];frozen={};hashes={}
    for folder,filename in SUITES:
        path=root/'cases'/filename
        frozen[folder]=json.loads(path.read_text(encoding='utf-8'))
        hashes[folder]=hashlib.sha256(path.read_bytes()).hexdigest()
    planned=sum(len(cases) for cases in frozen.values())
    overview=[dict(suite=folder,**case) for folder,cases in frozen.items() for case in cases]
    rows=[];by_suite=[];by_split=[];errors=[];all_metadata=[];all_integrity=[]
    for model in profiles:
        records=[]
        for folder,cases in frozen.items():
            path=root/folder/(model+'.json')
            if not path.is_file():path=root/folder/(model+'-partial.json')
            current=[]
            if path.is_file():
                report=json.loads(path.read_text(encoding='utf-8'))
                if report['backend']!=model or report['cases_sha256']!=hashes[folder]:
                    raise ValueError('Modell/Fallliste stimmt nicht mit dem eingefrorenen Versuch überein: '+str(path))
                if report.get('purpose')!='benchmark' or report['interpreter_version']!=payload['prompt_version']:
                    raise ValueError('Diagnose oder andere Promptfassung im Poster-Test: '+str(path))
                expected={case['id']:case for case in cases};seen=set()
                for record in report['results']:
                    ident=record['id']
                    if ident not in expected or ident in seen:raise ValueError('Unbekannter/doppelter Fall: '+str(path))
                    seen.add(ident)
                    if any(record.get(key)!=expected[ident].get(key) for key in ('text','expected','split','category','last')):
                        raise ValueError('Fall oder Sollantwort verändert: '+str(path)+' / '+ident)
                    current.append(dict(record,suite=folder))
                all_integrity.append(report.get('inference_integrity',{}))
                all_metadata.append(dict(model_profile=model,suite=folder,**report.get('model_metadata',{})))
            records.extend(current)
            by_suite.append(dict(suite=folder,**counts(model,current,len(cases))))
        row=counts(model,records,planned)
        state=next((state for state in info['models'] if state['model']==model),{})
        row['runtime_status']=state.get('status','unknown');row['runtime_error']=state.get('error','')
        if not row['evaluated'] and ('cuda out of memory' in row['runtime_error'].lower() or
                any('cuda out of memory' in r.get('error','').lower() for r in records)):
            row['status']='GPU-Speicher erschöpft – nicht messbar'
        rows.append(row)
        for split,n in Counter(case['split'] for case in overview).items():
            by_split.append(dict(split=split,**counts(model,[r for r in records if r['split']==split],n)))
        errors.extend(dict(model=model,suite=r['suite'],case_id=r['id'],text=r['text'],
            failure_kind=r.get('failure_kind','unknown'),error=r.get('error',''),
            expected=json.dumps(r['expected'],ensure_ascii=False),actual=json.dumps(r.get('actual'),ensure_ascii=False),
            raw=r.get('details',{}).get('raw','')) for r in records if not r.get('passed'))
    keys=('system_prompt','schema','contract_source')
    verified=bool(all_integrity) and all(all(values.get(k)==payload['integrity'][k] for k in keys) for values in all_integrity)
    if any(values.get(k) and values[k]!=payload['integrity'][k] for values in all_integrity for k in keys):
        raise ValueError('Systemprompt, Schema oder Validator weichen vom eingefrorenen Versuch ab.')
    condition_keys=('backend','quantization','gpu','python_version','torch_version','cuda_version','packages','generation_policy','settings',
                    'attention_implementation','grammar_policy')
    conditions_verified=bool(all_metadata) and all(all(k in meta for k in condition_keys) for meta in all_metadata)
    if any(len({json.dumps(meta[k],sort_keys=True) for meta in all_metadata if k in meta})>1 for k in condition_keys):
        raise ValueError('GPU, Laufzeit oder Decodierbedingungen unterscheiden sich im Poster-Test.')
    synthetic=any(meta.get('test_double') for meta in all_metadata)
    complete=all(row['complete'] for row in rows)
    unique_inputs=len({model_input(case) for case in overview})
    poster=root/'poster';poster.mkdir(exist_ok=True)
    result=dict(scope=CAPTION,planned_cases=planned,unique_inputs=unique_inputs,
        split_counts=dict(Counter(case['split'] for case in overview)),rows=rows,
        all_models_complete=complete,inference_integrity_verified=verified,
        conditions_verified=conditions_verified,synthetic_data=synthetic,
        semantic_comparison_ready=complete and verified and conditions_verified and not synthetic and all(row['valid'] for row in rows),
        case_hashes=hashes,source_sha256=info.get('source_sha256'),model_metadata=all_metadata)
    (poster/'poster-results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    write_csv(poster/'poster-metrics.csv',rows,list(rows[0]))
    write_csv(poster/'poster-by-suite.csv',by_suite,list(by_suite[0]))
    write_csv(poster/'poster-by-split.csv',by_split,list(by_split[0]))
    write_csv(poster/'poster-errors.csv',errors,['model','suite','case_id','text','failure_kind','error','expected','actual','raw'])
    table=[{'Modell':r['label'],'Fälle':f"{r['evaluated']}/{r['planned']}",
        'Exakt richtig':f"{r['exact']}/{r['planned']}" if r['complete'] else '',
        'Erfolgsquote (%)':round(100*r['exact_rate'],2) if r['exact_rate'] is not None else None,
        'Inhaltlich falsch':r['semantic_errors'],'Ungültig / Fehler':r['invalid'],
        'Technisch gescheiterte Versuche':r['runtime_failures'],
        'Ohne auswertbare Antwort':r['missing'],'Bearbeitung statt Rückfrage / Nichtänderung':r['undesired_edits'],
        'Median Antwortzeit gültiger Aufträge (s)':r['median_valid_seconds'],'Status':r['status']} for r in rows]
    write_csv(poster/'poster-table.csv',table,list(table[0]))
    case_rows=[dict(suite=case['suite'],id=case['id'],split=case['split'],category=case['category'],text=case['text'],
        model_input=model_input(case),expected=json.dumps(case['expected'],ensure_ascii=False)) for case in overview]
    write_csv(poster/'testfaelle.csv',case_rows,list(case_rows[0]))
    caption=(f"{planned} Fallinstanzen, {unique_inputs} unterschiedliche Modellrequests; "
             f"Aufteilung: {result['split_counts']}. "+CAPTION+
             '\nDie fünf vorgeschalteten Kontrollfälle zählen nicht zusätzlich in die Poster-Quote. '
             'Antwortzeit: Median der gültigen Aufträge nach den Kontrollfällen, ohne Gewichtsdownload und Modellladen. '
             'Schraffur kennzeichnet ungültige Antworten; Punktmuster fehlende Antworten/technische Abbrüche, keine statistische Unsicherheit.\n')
    if not complete:caption+='UNVOLLSTÄNDIG: Mindestens ein Modell hat nicht für alle Fälle eine Antwort geliefert. Technische Abbrüche ohne Antwort sind keine 0-%-Erfolgsquote.\n'
    if not result['semantic_comparison_ready']:caption+='Keine gesicherte semantische Rangfolge aus diesem Lauf; Status, Fehler und Protokoll prüfen.\n'
    if synthetic:caption+='TESTDATEN: kontrollierte Testdoubles, keine gemessenen Qwen-Ergebnisse.\n'
    (poster/'poster-caption.txt').write_text(caption,encoding='utf-8')
    lines=['| Modell | Exakt richtig | Inhaltlich falsch | Ungültige Antworten | Technische Abbrüche | Status |','|---|---:|---:|---:|---:|---|']
    lines += [f"| {r['label']} | {str(r['exact'])+'/'+str(r['planned']) if r['complete'] else 'nicht messbar / unvollständig'} | {r['semantic_errors']} | {r['invalid']} | {r['runtime_failures']} | {r['status']} |" for r in rows]
    (poster/'poster-table.md').write_text('\n'.join(lines)+'\n\n'+caption,encoding='utf-8')
    if make_plots:
        try:plot_poster(result,poster)
        except Exception as error:
            result['plot_error']=str(error)
            (poster/'poster-results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
            print('Poster-Tabellen gespeichert; Diagrammexport fehlgeschlagen:',error,flush=True)
    print((poster/'poster-table.md').read_text(encoding='utf-8'),flush=True)
    return result


def plot_poster(result,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter,MaxNLocator
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':11,'figure.facecolor':'white',
                         'axes.facecolor':'white','savefig.facecolor':'white','hatch.linewidth':1.0}):
        rows=result['rows'];fig,axes=plt.subplots(1,2,figsize=(13,4.8),gridspec_kw={'width_ratios':[1.55,1]})
        fig.subplots_adjust(left=.22,right=.96,top=.79,bottom=.28,wspace=.55)
        for i,row in enumerate(rows):
            n=row['planned'];left=0;color=COLORS[row['model']]
            for value,face,edge,hatch in ((row['exact'],color,color,None),(row['semantic_errors'],'#E6EAF0','#FFFFFF',None),
                                          (row['invalid'],'#FCE4E3','#B45855','///'),(row['missing'],'#FFFFFF','#AAB4C0','...')):
                axes[0].barh(i,value/n,left=left/n,height=.56,color=face,edgecolor=edge,hatch=hatch,linewidth=1)
                left+=value
            label=f"{row['exact']}/{n}" if row['complete'] else f"{row['evaluated']}/{n} auswertbar"
            axes[0].text(1.025,i,label,va='center',fontsize=10)
            seconds=row['median_valid_seconds']
            if seconds is None:axes[1].text(.02,i,'keine gültige Ausgabe',va='center',fontsize=9,transform=axes[1].get_yaxis_transform())
            else:
                axes[1].barh(i,seconds,color=color,height=.56)
                axes[1].annotate(f'{seconds:.2f} s',(seconds,i),xytext=(5,0),textcoords='offset points',va='center',fontsize=10)
        axes[0].set_yticks(range(len(rows)),[r['label'].replace('-Instruct','\nInstruct') for r in rows]);axes[1].set_yticks(range(len(rows)),[])
        axes[0].set_xlim(0,1);axes[0].xaxis.set_major_formatter(PercentFormatter(1))
        axes[0].set_title('Auftrag vollständig korrekt',loc='left',fontweight='bold',pad=16)
        axes[0].set_xlabel('Anteil an allen geplanten Fällen')
        axes[1].set_title('Antwortzeit',loc='left',fontweight='bold',pad=16)
        axes[1].set_xlabel('Median pro gültigem Auftrag (s)');axes[1].margins(x=.3)
        axes[1].xaxis.set_major_locator(MaxNLocator(nbins=4,min_n_ticks=3))
        for ax in axes:
            ax.set_ylim(len(rows)-.5,-.5);ax.grid(axis='x',color='#DDE3EA',alpha=.7);ax.set_axisbelow(True)
            for spine in ('top','right','left'):ax.spines[spine].set_visible(False)
            ax.spines['bottom'].set_color('#AAB4C0');ax.tick_params(axis='y',length=0,pad=10)
        fig.legend(handles=[Patch(color='#657D95',label='exakt korrekt'),Patch(color='#E6EAF0',label='inhaltlich falsch'),
                            Patch(facecolor='#FCE4E3',edgecolor='#B45855',hatch='///',label='ungültig / Fehler'),
                            Patch(facecolor='white',edgecolor='#AAB4C0',hatch='...',label='ohne Antwort / nicht ausgeführt')],
                   loc='lower center',bbox_to_anchor=(.56,.09),ncol=2,frameon=False,fontsize=9)
        fig.suptitle(f"Qwen · Projektinterner Sprachtest ({result['planned_cases']} Fälle)",x=.22,ha='left',fontweight='bold',fontsize=15)
        note=f"{result['unique_inputs']} unterschiedliche Requests · bekannte Regression / Entwicklung · kein unabhängiger Test"
        if result['synthetic_data']:note='TESTDATEN – KEINE GEMESSENEN QWEN-ERGEBNISSE'
        elif not result['all_models_complete']:note='UNVOLLSTÄNDIG – Status und fehlende Messungen beachten'
        elif not result['semantic_comparison_ready']:note='Technische Fehler / unbestätigte Bedingungen – keine gesicherte semantische Rangfolge'
        fig.text(.22,.035,note,fontsize=9,color='#526070')
        for ext in ('.png','.pdf','.svg'):fig.savefig(output/('qwen-poster'+ext),dpi=300,bbox_inches='tight')
        plt.close(fig)
