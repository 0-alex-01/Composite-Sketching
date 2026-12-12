"""Interactive real-model sequence evaluation; mask/seed choices remain human."""
from io import BytesIO
import json
from pathlib import Path
import time

from src.face_retrieval.dataset import read_rgb
from src.integrated_prototype.session import IntegratedSession,ExistingTools
from src.integrated_prototype.model_pool import ModelPool,ManagedActions,ManagedInpainter
from src.integrated_prototype.colab_runtime import CachedLandmarks


def run(image_paths,config,output,*,use_qwen=True,model_profile='qwen3-14b',allow_download=False,
        show=lambda image:None,ask=input,variant_count=3):
    """Use show=display in Colab. No auto choice based on a reference picture."""
    cases=json.loads(Path(config).read_text(encoding='utf-8'))['sequences']
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    pool=ModelPool();reports=[]
    try:
        for path in image_paths:
            path=Path(path);image=read_rgb(path);source=BytesIO();image.save(source,format='PNG')
            detect=CachedLandmarks()
            tools=ExistingTools(detect=detect,inpainter=ManagedInpainter(pool,allow_download=allow_download))
            for case in cases:
                folder=output/path.stem/case['id'];folder.mkdir(parents=True,exist_ok=True)
                session=IntegratedSession(folder,tools=tools,engine=ManagedActions(pool,allow_download=allow_download,model_profile=model_profile) if use_qwen else None)
                session.load(source.getvalue())
                report=dict(image=str(path),sequence=case['id'],steps=[],status='running')
                for text in case['steps']:
                    started=time.perf_counter();row=dict(instruction=text)
                    try:
                        session.interpret(text)
                        if session.pending:
                            pending=session.pending
                            if pending['mask'] is not None:
                                from PIL import Image
                                show(Image.composite(Image.new('RGB',image.size,'#b7a3ff'),session.current,pending['mask']))
                                if ask('Maske für „'+text+'“ korrekt? [ja/nein] ').strip().lower() not in ('ja','j','yes','y'):
                                    raise ValueError('Maske vom Menschen verworfen.')
                            if pending.get('geometry_preview') is not None:
                                show(pending['geometry_preview'])
                                if ask('Ohrkonturen korrekt? [ja/nein] ').strip().lower() not in ('ja','j','yes','y'):
                                    raise ValueError('Ohrkonturen verworfen.')
                            if pending['plan']['tool']=='inpaint':
                                session.generate_variants(count=variant_count,reviewed=True,progress=print)
                                for i,candidate in enumerate(session.variants['candidates'],1):
                                    print('Variante',i,'Seed',candidate['seed']);show(candidate['image'])
                                selected=int(ask('Welche Variante übernehmen? 1..N; 0 verwirft alle: '))
                                if selected==0:
                                    session.variants=None;session.pending=None;row['status']='discarded'
                                elif 1<=selected<=len(session.variants['candidates']):
                                    session.select_variant(session.variants['candidates'][selected-1]['id'],session.variants['id'])
                                else:raise ValueError('Ungültige Variantenwahl.')
                            else:session.apply(reviewed=True)
                        elif session.question:
                            raise ValueError('Rückfrage statt Änderung: '+session.question[1])
                        row.setdefault('status','executed')
                        row['cursor']=session.cursor;show(session.current)
                        (folder/'session.zip').write_bytes(session.export_bundle())
                    except Exception as error:
                        row.update(status='failed_or_requires_input',error=str(error))
                    row['seconds']=time.perf_counter()-started;report['steps'].append(row)
                    (folder/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
                    if row['status']=='failed_or_requires_input':break
                report['status']='complete' if len(report['steps'])==len(case['steps']) and all(r['status'] in ('executed','discarded') for r in report['steps']) else 'incomplete'
                (folder/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
                reports.append(report)
    finally:pool.close()
    return reports
