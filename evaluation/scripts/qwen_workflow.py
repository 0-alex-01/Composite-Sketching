"""Qwen diagnosis or complete poster comparison; retain every model and report."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import traceback

from evaluation.scripts.language_evaluation import run
from src.face_actions.prepare_colab import build_payload
from src.face_actions.runtime import load_engine
from src.integrated_prototype.model_pool import dispose,reclaim
from src.llm_edit.colab_runtime import MODEL_PROFILES

SUITES=(('language','language_cases_v13.json'),('dialogue-v14','language_cases_v14_dialogue.json'),
        ('dialogue-v15','language_cases_v15_dialogue.json'))
CONTROL_IDS=('L01','L07','L27','L37','L39')


def run_qwen_test(project,output_root,profiles,*,run_full=False,allow_download=False,source_sha256=None,factory=None,make_plots=True):
    if not isinstance(profiles,(list,tuple)) or not profiles or len(set(profiles))!=len(profiles) or any(p not in MODEL_PROFILES for p in profiles):
        raise ValueError('Eindeutige Liste bekannter Qwen-Modellprofile angeben.')
    project=Path(project)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output=Path(output_root)/('qwen-'+stamp);output.mkdir(parents=True,exist_ok=False)
    cases_dir=output/'cases';cases_dir.mkdir()
    for _,name in SUITES:shutil.copyfile(project/'evaluation/datasets'/name,cases_dir/name)
    cases=json.loads((cases_dir/SUITES[0][1]).read_text(encoding='utf-8'))
    controls=[case for ident in CONTROL_IDS for case in cases if case['id']==ident]
    if len(controls)!=len(CONTROL_IDS):raise ValueError('Kontrollfälle fehlen in der eingefrorenen Fallliste.')
    control_path=cases_dir/'diagnostic-cases.json'
    control_path.write_text(json.dumps(controls,ensure_ascii=False,indent=2),encoding='utf-8')
    base_payload=build_payload()
    (output/'payload.json').write_text(json.dumps(base_payload,ensure_ascii=False,indent=2),encoding='utf-8')
    info=dict(created_utc=stamp,source_sha256=source_sha256,run_full=run_full,profiles=list(profiles),
        control_ids=list(CONTROL_IDS),models=[],scope='Language only; complete regression/development comparison.' if run_full else 'Short diagnosis, not a full model benchmark.')
    def save():
        path=output/'run-info.json';temporary=path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8');temporary.replace(path)
    save()
    print('Dauerhafter Ergebnisordner:',output,flush=True)
    for name in profiles:
        engine=None;state=dict(model=name,status='loading');info['models'].append(state);save()
        try:
            payload=dict(base_payload,model_profile=name,allow_model_download=allow_download)
            engine=(factory or load_engine)(payload)
            state['status']='diagnostic_running';save()
            diagnostic=run(name,control_path,output/'diagnostics',engine=engine,make_plots=False,purpose='diagnostic')
            state.update(diagnostic_valid=diagnostic['valid_outputs'],diagnostic_exact=diagnostic['passed'],diagnostic_total=diagnostic['total'])
            if diagnostic['status'].startswith('aborted_'):
                state.update(status=diagnostic['status'],error=diagnostic['results'][-1].get('error'))
                print(name,': technisch blockiert; keine Qualitätsquote und kein Volltest für dieses Modell.',flush=True)
                continue
            if diagnostic['valid_outputs']==0:
                if not run_full:
                    state['status']='diagnostic_failed'
                    print(name,': kein gültiger Kontrollauftrag; Rohantworten/Fehler in diagnostics/.',flush=True)
                    continue
                print(name,': kein gültiger Kontrollauftrag. Poster-Test führt dennoch dieselben vollständigen Fälle aus; Fehler zählen mit.',flush=True)
            if not run_full:
                state['status']='diagnostic_only'
                print(name,': Kurzdiagnose beendet. Vollvergleich erst nach Prüfung mit RUN_FULL_EVALUATION=True.',flush=True)
                continue
            state['status']='benchmark_running';save()
            state['suites']={}
            for folder,filename in SUITES:
                # Plotting must not prevent the remaining measurements.
                report=run(name,cases_dir/filename,output/folder,engine=engine,make_plots=False)
                state['suites'][folder]={key:report[key] for key in ('status','total','passed','valid_outputs','invalid_outputs')}
                save()
                if report['status'].startswith('aborted_'):
                    state.update(status=report['status'],error=report['results'][-1].get('error'));break
            if not state['status'].startswith('aborted_'):
                state['status']='completed_with_errors' if any(r['invalid_outputs'] for r in state['suites'].values()) else 'completed'
        except Exception as error:
            state.update(status='error',error=str(error),error_type=type(error).__name__,traceback=traceback.format_exc())
            if hasattr(error,'cache_storage'):
                state.update(failure_kind=error.failure_kind,cache_storage=error.cache_storage)
            print(name,'nicht vollständig ausgeführt:',error,flush=True)
        finally:
            save()
            if engine is not None:dispose(engine)
            engine=None;reclaim()
    if run_full:
        from evaluation.scripts.compare_language_reports import compare
        for folder,_ in SUITES:
            reports=[output/folder/(name+'.json') for name in profiles]
            available=[path for path in reports if path.is_file()]
            if available:
                try:compare(available,output/folder/'comparison',make_plots=make_plots)
                except Exception as error:
                    info.setdefault('comparison_errors',{})[folder]=dict(error=str(error),traceback=traceback.format_exc())
                    save();print('Vergleichsexport fehlgeschlagen; Einzelberichte bleiben erhalten:',error,flush=True)
        from evaluation.scripts.qwen_poster import export_poster
        try:
            export_poster(output,make_plots=make_plots)
            info['poster']='poster/';save()
        except Exception as error:
            info['poster_error']=dict(error=str(error),traceback=traceback.format_exc())
            save();print('Poster-Export fehlgeschlagen; Einzelberichte bleiben erhalten:',error,flush=True)
    archive=Path(shutil.make_archive(str(output),'zip',root_dir=output))
    print('Gesicherte Diagnose/Ergebnisse:',archive,flush=True)
    return dict(output=output,archive=archive,models=info['models'],poster=output/'poster' if info.get('poster') else None)
