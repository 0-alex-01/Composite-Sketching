"""Reproduce the comparison from immutable Colab ZIPs; no model inference/downloads.

Run from the repository root with .venv/Scripts/python.exe and this file's path.
Only JSON is read from the archives; their embedded Python is never executed.
"""
from collections import Counter,defaultdict
from contextlib import redirect_stdout
from datetime import datetime,timezone
from io import StringIO
import hashlib
import json
from pathlib import Path
import statistics
import sys
from zipfile import ZipFile

OUTPUT=Path(__file__).resolve().parent
ROOT=OUTPUT.parents[2]
sys.path.insert(0,str(ROOT))

from evaluation.scripts.qwen_poster import export_poster,write_csv,LABELS
from evaluation.scripts.qwen_workflow import SUITES
from evaluation.scripts.language_diagnostics import model_input
from src.face_actions.contract import decode_semantic,signature,unique_fields
from src.face_actions.prepare_colab import build_payload

SOURCES={
    'qwen2.5-1.5b':'qwen2_5-1_5-20261217T171722056816Z.zip',
    'qwen3-4b':'qwen-3-4-20261217T164118091425Z.zip',
    'qwen3-14b':'qwen-3-14-20261217T152955505894Z.zip',
}
KINDS=('Abweichende Werkzeugparameter','Unnötige Rückfrage','Änderung unterlassen',
       'Hilfe statt Änderung','Bearbeitung statt Nichtbearbeitung',
       'Abweichender Rückfragegrund','Andere Nichtbearbeitungsentscheidung')


def sha(data):return hashlib.sha256(data).hexdigest()


def mismatch(row):
    if row['passed']:return 'Korrekt'
    expected=row['expected'];status=row['decoded']['status']
    if isinstance(expected,dict):
        return {'edit':KINDS[0],'clarify':KINDS[1],'noop':KINDS[2],'help':KINDS[3]}[status]
    if status=='edit':return KINDS[4]
    if expected[0]==status=='clarify':return KINDS[5]
    return KINDS[6]


def compact(value):
    if isinstance(value,list):return '.'.join(value)
    return ' '.join(str(value[k]) for k in ('tool','region','operation','direction','style','color','intensity','selection') if k in value)


def cell(value):return str(value).replace('|','\\|').replace('\n','<br>')


def mouth_width_alias(records):
    """Verify the actual current adapters on fixed control points, without images."""
    import numpy as np
    from src.llm_edit.catalog import parameters
    from src.warping.mouth.shapes import target_shape as mouth_target
    from src.warping.lips.shapes import target_shape as lip_target
    region=dict(points=[[10,30],[20,24],[27,22],[30,25],[33,22],[40,24],
                        [50,30],[40,37],[30,40],[20,37],[30,29],[30,32]])
    evidence=[]
    for model,rows in records.items():
        for row in rows:
            expected,actual=row['expected'],row['actual']
            if not isinstance(expected,dict) or not isinstance(actual,dict) or row['passed']:continue
            if expected.get('tool')!='warp' or expected.get('region')!='mouth' or expected.get('operation')!='width':continue
            if actual!=dict(expected,region='lips'):continue
            checks=[]
            for intensity in ('small','medium','strong'):
                for direction in ('increase','decrease'):
                    a=dict(expected,intensity=intensity,direction=direction)
                    b=dict(actual,intensity=intensity,direction=direction)
                    left=mouth_target(region,parameters(a,region),'mouth')
                    right=lip_target(region,parameters(b,region),'lips')
                    assert np.array_equal(left,right)
                    checks.append(dict(intensity=intensity,direction=direction,max_absolute_difference=float(np.max(np.abs(left-right)))))
            evidence.append(dict(model=model,suite=row['suite'],id=row['id'],text=row['text'],
                strict_score_unchanged=True,diagnosis='Same width control calculation on the same landmark points; no image execution.',
                checks=checks))
    return evidence


def load_runs():
    records={};infos=[];sources=[];reference=None
    current=build_payload()
    for model,name in SOURCES.items():
        path=ROOT/'evaluation/qwen_stuff'/name
        with ZipFile(path) as archive:
            info=json.loads(archive.read('run-info.json'));payload=json.loads(archive.read('payload.json'))
            assert info['profiles']==[model] and info['run_full']
            assert payload['integrity']==current['integrity'],'Current local validator/contract differs from saved run.'
            for key,digest in payload['integrity'].items():
                value=payload[key]
                assert sha((value if isinstance(value,str) else json.dumps(value,sort_keys=True)).encode())==digest
            case_bytes={filename:archive.read('cases/'+filename) for _,filename in SUITES}
            identity=(info['source_sha256'],payload['integrity'],{k:sha(v) for k,v in case_bytes.items()})
            if reference is None:
                reference=identity
                (OUTPUT/'payload.json').write_bytes(archive.read('payload.json'))
                (OUTPUT/'cases').mkdir(exist_ok=True)
                for filename,data in case_bytes.items():(OUTPUT/'cases'/filename).write_bytes(data)
            assert identity==reference,'Source, payload or case lists differ.'
            rows=[]
            for folder,filename in SUITES:
                report_path=folder+'/'+model+'.json';report_bytes=archive.read(report_path)
                report=json.loads(report_bytes);cases=json.loads(case_bytes[filename]);by_id={c['id']:c for c in cases}
                assert report['backend']==model and report['purpose']=='benchmark' and report['complete']
                assert report['cases_sha256']==sha(case_bytes[filename])
                assert report['inference_integrity']=={k:payload['integrity'][k] for k in ('system_prompt','schema','contract_source')}
                assert {r['id'] for r in report['results']}==set(by_id) and len(report['results'])==len(cases)
                for record in report['results']:
                    case=by_id[record['id']]
                    assert all(record.get(k)==case.get(k) for k in ('text','expected','last','split','category'))
                    assert record['model_input']==model_input(case)
                    decoded=decode_semantic(record['details']['raw']);actual=signature(decoded)
                    assert record['schema_valid'] and actual==record['actual']
                    assert (actual==case['expected'])==record['passed']
                    details=record['details'];settings=details['generation_settings']
                    assert settings['mode']=='greedy_search' and settings['do_sample'] is False and settings['num_beams']==1
                    assert details['ended_with_eos'] and not details['token_limit_reached']
                    assert details['system_prompt_sha256']==payload['integrity']['system_prompt']
                    rows.append(dict(record,suite=folder,decoded=decoded))
                assert sum(r['passed'] for r in report['results'])==report['passed']
                (OUTPUT/folder).mkdir(exist_ok=True);(OUTPUT/report_path).write_bytes(report_bytes)
            (OUTPUT/'diagnostics').mkdir(exist_ok=True)
            (OUTPUT/'diagnostics'/(model+'.json')).write_bytes(archive.read('diagnostics/'+model+'.json'))
            records[model]=rows;infos.append(info)
            sources.append(dict(model=model,path=path.relative_to(ROOT).as_posix(),sha256=sha(path.read_bytes()),
                created_utc=info['created_utc'],model_states=info['models']))
    info=dict(created_utc=max(i['created_utc'] for i in infos),source_sha256=reference[0],
        run_full=True,profiles=list(SOURCES),models=[state for i in infos for state in i['models']],
        scope='Offline aggregation of three saved runs; no new model requests.',
        aggregation_created_utc=datetime.now(timezone.utc).isoformat(),sources=sources)
    (OUTPUT/'run-info.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    return records,sources


def plot_errors(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    palette=['#D45C65','#E8AB42','#7187A3','#A4B5C9','#AA58A4','#4B9D99','#B9C9C7']
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,'figure.facecolor':'white','axes.facecolor':'white'}):
        fig,axis=plt.subplots(figsize=(12,5.5));fig.subplots_adjust(left=.25,right=.93,top=.81,bottom=.33)
        left=np.zeros(len(rows))
        for kind,color in zip(KINDS,palette):
            values=[row['errors'].get(kind,0) for row in rows]
            axis.barh(range(len(rows)),values,left=left,color=color,label=kind,height=.6,edgecolor='white')
            for i,n in enumerate(values):
                if n>=3:axis.text(left[i]+n/2,i,str(n),ha='center',va='center',fontsize=9,color='#172C3C')
            left+=values
        for i,row in enumerate(rows):axis.text(left[i]+1,i,str(sum(row['errors'].values())),va='center')
        axis.set_yticks(range(len(rows)),[LABELS[row['model']].replace('-Instruct','\nInstruct') for row in rows])
        axis.invert_yaxis();axis.set_xlim(0,max(left)+8);axis.set_xlabel('Anzahl nicht exakt passender Entscheidungen')
        axis.grid(axis='x',color='#DDE3EA',alpha=.6);axis.set_axisbelow(True)
        for spine in ('top','right','left'):axis.spines[spine].set_visible(False)
        axis.tick_params(axis='y',length=0,pad=10)
        fig.suptitle('Qwen · Unterschiedliche Fehlermuster',x=.25,ha='left',fontweight='bold',fontsize=15)
        fig.text(.25,.87,'Alle 348 Antworten sind vertragsgültig; Einordnung nach festem Sollauftrag.',color='#526070')
        fig.legend(*axis.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.56,.04),ncol=2,frameon=False,fontsize=9)
        for ext in ('.png','.pdf','.svg'):fig.savefig(OUTPUT/('error-patterns'+ext),dpi=300,bbox_inches='tight')
        plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    records,sources=load_runs()
    with redirect_stdout(StringIO()):poster=export_poster(OUTPUT)
    assert poster['semantic_comparison_ready'] and not poster['synthetic_data']
    aliases=mouth_width_alias(records)
    (OUTPUT/'adapter-aliases.json').write_text(json.dumps(aliases,ensure_ascii=False,indent=2),encoding='utf-8')
    summary=[];error_rows=[];field_rows=[];group_rows=[]
    for model,rows in records.items():
        errors=Counter(mismatch(r) for r in rows if not r['passed'])
        edits=[r for r in rows if isinstance(r['expected'],dict)];other=[r for r in rows if isinstance(r['expected'],list)]
        summary.append(dict(model=model,total=len(rows),exact=sum(r['passed'] for r in rows),
            exact_percent=100*sum(r['passed'] for r in rows)/len(rows),errors=dict(errors),
            edit_exact=sum(r['passed'] for r in edits),edit_total=len(edits),
            nonedit_exact=sum(r['passed'] for r in other),nonedit_total=len(other),
            median_seconds=statistics.median(r['seconds'] for r in rows),
            width_adapter_alias_cases=sum(a['model']==model for a in aliases),
            max_torch_allocated_gib=max(r['details']['gpu_memory_after']['peak_allocated_bytes'] for r in rows)/2**30,
            max_torch_reserved_gib=max(r['details']['gpu_memory_after']['peak_reserved_bytes'] for r in rows)/2**30,
            unique_requests=len({r['model_input'] for r in rows})))
        for r in rows:
            if r['passed']:continue
            differences=[dict(field=k,expected=r['expected'].get(k),actual=r['actual'].get(k))
                for k in sorted(set(r['expected'])|set(r['actual'])) if r['expected'].get(k)!=r['actual'].get(k)] if isinstance(r['expected'],dict) and isinstance(r['actual'],dict) else []
            error_rows.append(dict(model=model,suite=r['suite'],id=r['id'],text=r['text'],kind=mismatch(r),
                expected=json.dumps(r['expected'],ensure_ascii=False),actual=json.dumps(r['actual'],ensure_ascii=False),
                question=r['decoded']['question'],field_differences=json.dumps(differences,ensure_ascii=False),raw=r['details']['raw']))
            field_rows.extend(dict(model=model,suite=r['suite'],id=r['id'],**d) for d in differences)
        for grouping in ('suite','split','category'):
            groups=defaultdict(list)
            for r in rows:groups[r[grouping]].append(r)
            for label,group in groups.items():group_rows.append(dict(model=model,grouping=grouping,label=label,total=len(group),exact=sum(r['passed'] for r in group)))
    keys=[(r['suite'],r['id']) for r in records['qwen3-4b']]
    by_model={m:{(r['suite'],r['id']):r for r in rows} for m,rows in records.items()}
    pairs=Counter();wide=[]
    for key in keys:
        a=by_model['qwen3-4b'][key];b=by_model['qwen3-14b'][key]
        group='beide_korrekt' if a['passed'] and b['passed'] else 'nur_4b_korrekt' if a['passed'] else 'nur_14b_korrekt' if b['passed'] else 'beide_falsch'
        pairs[group]+=1
        row=dict(suite=key[0],id=key[1],text=a['text'],split=a['split'],category=a['category'],pair_group=group,
            expected=json.dumps(a['expected'],ensure_ascii=False),last=json.dumps(a.get('last'),ensure_ascii=False))
        for model in SOURCES:
            r=by_model[model][key]
            row[model+'_correct']=r['passed'];row[model+'_actual']=compact(r['actual'])
            row[model+'_question']=r['decoded']['question'];row[model+'_error_kind']=mismatch(r)
        wide.append(row)
    # Compare interpretation with the earlier malformed 4B output; never repair or rescore its strict result.
    old_target={}
    with ZipFile(ROOT/'evaluation/qwen_stuff/qwen-20261217T094829457791Z.zip') as archive:
        for folder,_ in SUITES:
            for row in json.loads(archive.read(folder+'/qwen3-4b.json'))['results']:
                value=json.loads(row['details']['raw'],object_pairs_hook=unique_fields);expected=row['expected']
                old_target[(folder,row['id'])]=(value.get('status')=='edit' and value.get('action')==expected) if isinstance(expected,dict) else [value.get('status'),value.get('reason')]==expected and value.get('action') is None
    unchanged=all(old_target[k]==by_model['qwen3-4b'][k]['passed'] for k in keys)
    result=dict(sources=sources,source_sha256=poster['source_sha256'],conditions_verified=poster['conditions_verified'],
        inference_integrity_verified=poster['inference_integrity_verified'],new_gpu_inference=False,
        original_scores_modified=False,summary=summary,paired_4b_14b=dict(pairs),
        old_4b_interpretations_match_new_pass_vector=unchanged)
    (OUTPUT/'comparison-summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    write_csv(OUTPUT/'all-cases.csv',wide,list(wide[0]))
    write_csv(OUTPUT/'all-errors.csv',error_rows,list(error_rows[0]))
    write_csv(OUTPUT/'field-errors.csv',field_rows,list(field_rows[0]))
    write_csv(OUTPUT/'group-metrics.csv',group_rows,list(group_rows[0]))
    write_csv(OUTPUT/'error-patterns.csv',[dict(model=row['model'],**{kind:row['errors'].get(kind,0) for kind in KINDS}) for row in summary],['model',*KINDS])
    lines=['# Inhaltlich abweichende Antworten: Qwen3-4B und Qwen3-14B','',
        'Unveränderte Sollantworten. Eine Rückfrage ist hier eine Fehlentscheidung, wenn laut Projektvertrag ein eindeutiger ausführbarer Wunsch vorliegt. Die genaue Formulierung von Fragen ist nicht Teil der automatischen Erfolgsquote.','']
    for group,title in [('nur_14b_korrekt','Nur 14B korrekt'),('nur_4b_korrekt','Nur 4B korrekt'),('beide_falsch','Beide falsch')]:
        lines += ['## '+title+' ('+str(pairs[group])+')','',
            '| Fall | Wunsch / Kontext | Soll | 4B | 14B |','|---|---|---|---|---|']
        for key in keys:
            a=by_model['qwen3-4b'][key];b=by_model['qwen3-14b'][key]
            entry=next(r for r in wide if (r['suite'],r['id'])==key)
            if entry['pair_group']!=group:continue
            request=a['text']+('\nVorher: '+compact(a['last']) if a.get('last') else '')
            response=lambda r:compact(r['actual'])+('\nFrage: '+r['decoded']['question'] if r['decoded']['question'] else '')
            lines.append('| '+' | '.join(cell(v) for v in [key[0]+'/'+key[1],request,compact(a['expected']),response(a),response(b)])+' |')
        lines.append('')
    (OUTPUT/'fehlervergleich.md').write_text('\n'.join(lines),encoding='utf-8')
    caption=OUTPUT/'poster/poster-caption.txt'
    caption.write_text(caption.read_text(encoding='utf-8')+
        '\nQualitative Nachprüfung: Bei 4B sind L16 und D08 dieselbe Mundbreiten-Anfrage mit lips.width statt mouth.width. '
        'Die aktuelle Breitenberechnung ist auf identischen Kontrollpunkten gleich; die strenge Quote bleibt unverändert. '
        'Die automatische Quote bewertet den genauen Rückfragetext nicht. Siehe REPORT.md und adapter-aliases.json.\n',encoding='utf-8')
    plot_errors(summary)
    for item in summary:print(json.dumps(item,ensure_ascii=True))
    print('Paired comparison:',dict(pairs));print('Old/new 4B interpretation vector identical:',unchanged)
    # Verify inputs were not modified by the analysis.
    assert all(sha((ROOT/s['path']).read_bytes())==s['sha256'] for s in sources)


if __name__=='__main__':main()
